#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, RunEvent};

#[cfg(target_os = "windows")]
use std::os::windows::fs::MetadataExt;
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;
#[cfg(target_os = "windows")]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x00000400;

#[cfg(target_os = "windows")]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    type Handle = *mut c_void;
    type Bool = i32;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x00002000;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<JobObjectExtendedLimitInformation>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: i32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> Bool;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    pub struct JobObject(Handle);

    unsafe impl Send for JobObject {}
    unsafe impl Sync for JobObject {}

    impl JobObject {
        pub fn new_kill_on_close() -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() || job == (-1isize) as Handle {
                    return None;
                }
                let mut info = JobObjectExtendedLimitInformation::default();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    let _ = CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }

        pub fn assign(&self, child: &Child) -> bool {
            let proc_handle = child.as_raw_handle() as Handle;
            if proc_handle.is_null() || proc_handle == (-1isize) as Handle {
                return false;
            }
            unsafe { AssignProcessToJobObject(self.0, proc_handle) != 0 }
        }
    }

    impl Drop for JobObject {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != (-1isize) as Handle {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }
}

struct SidecarState {
    port: Mutex<Option<u16>>,
    child: Mutex<Option<Child>>,
    init_lock: Mutex<()>,
    #[cfg(target_os = "windows")]
    job: Option<win_job::JobObject>,
}

fn configure_hidden(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn kill_child_tree(child: &mut Child) {
    #[cfg(target_os = "windows")]
    {
        let pid = child.id();
        if pid > 0 {
            let mut tk = Command::new("taskkill.exe");
            configure_hidden(&mut tk);
            tk.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .args(["/F", "/T", "/PID", &pid.to_string()]);
            let _ = tk.status();
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn emit_step(app: &AppHandle, msg: impl Into<String>) {
    let s = msg.into();
    let _ = app.emit("bootstrap-progress", s);
}

fn is_suite_root(dir: &Path) -> bool {
    dir.join("pyproject.toml").is_file() && dir.join("hullres_api").is_dir() && dir.join("hullres").is_dir()
}

fn discover_suite_root() -> Result<PathBuf, String> {
    if let Ok(env_root) = std::env::var("HULLRES_ROOT") {
        let p = PathBuf::from(env_root);
        if is_suite_root(&p) {
            return Ok(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            if let Some(ref d) = cur {
                if is_suite_root(d) {
                    return Ok(d.clone());
                }
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        for _ in 0..5 {
            if let Some(ref d) = cur {
                if is_suite_root(d) {
                    return Ok(d.clone());
                }
                cur = d.parent().map(|p| p.to_path_buf());
            }
        }
    }

    Err("Could not locate Adriti Maritime Studio project root (pyproject.toml + hullres_api). Place Adriti_Maritime_Studio.exe inside the unpacked suite folder or set HULLRES_ROOT.".to_string())
}

#[cfg(target_os = "windows")]
fn download_file_windows(url: &str, dest: &Path) -> bool {
    if let Some(parent) = dest.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let dest_str = dest.to_string_lossy().to_string();
    let mut curl = Command::new("curl.exe");
    configure_hidden(&mut curl);
    if let Ok(st) = curl.args(["-L", "-f", "-sS", "-o", &dest_str, url]).status() {
        if st.success() && dest.is_file() && dest.metadata().map(|m| m.len() > 1024).unwrap_or(false) {
            return true;
        }
    }
    let ps_cmd = format!(
        "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '{}' -OutFile '{}'",
        url.replace('\'', "''"),
        dest_str.replace('\'', "''")
    );
    let mut ps = Command::new("powershell.exe");
    configure_hidden(&mut ps);
    if let Ok(st) = ps
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps_cmd])
        .status()
    {
        if st.success() && dest.is_file() && dest.metadata().map(|m| m.len() > 1024).unwrap_or(false) {
            return true;
        }
    }
    false
}

#[cfg(target_os = "windows")]
fn is_webview2_installed() -> bool {
    for base in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
        if let Some(dir) = std::env::var_os(base) {
            let wd = PathBuf::from(dir).join(r"Microsoft\EdgeWebView\Application");
            if let Ok(folders) = wd.read_dir() {
                if folders.flatten().any(|x| x.path().join("msedgewebview2.exe").is_file()) {
                    return true;
                }
            }
        }
    }
    let keys = [
        r"HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
        r"HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
        r"HKCU\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
    ];
    for k in keys {
        let mut reg = Command::new("reg.exe");
        configure_hidden(&mut reg);
        if let Ok(out) = reg.args(["query", k, "/v", "pv"]).output() {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                if !txt.contains("0.0.0.0") && txt.contains("REG_SZ") {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(target_os = "windows")]
fn is_vc_redist_installed() -> bool {
    let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
    let sys32 = PathBuf::from(sys_root).join("System32");
    sys32.join("vcruntime140.dll").is_file()
        && sys32.join("vcruntime140_1.dll").is_file()
        && sys32.join("msvcp140.dll").is_file()
        && sys32.join("vcomp140.dll").is_file()
}

#[cfg(target_os = "windows")]
fn ensure_windows_system_prereqs_before_gui() {
    let suite_root = discover_suite_root().ok();
    let prereqs_dir = suite_root.as_ref().map(|r| r.join("tools").join("prereqs"));
    let temp_dir = std::env::temp_dir();

    // 1. Microsoft Visual C++ 2015-2022 Redistributable (x64)
    if !is_vc_redist_installed() {
        let bundled_vc = prereqs_dir
            .as_ref()
            .map(|d| d.join("vc_redist.x64.exe"))
            .filter(|p| p.is_file());
        let installer_path = if let Some(p) = bundled_vc {
            Some(p)
        } else {
            let dl_target = temp_dir.join("adriti_vc_redist.x64.exe");
            if download_file_windows("https://aka.ms/vs/17/release/vc_redist.x64.exe", &dl_target) {
                Some(dl_target)
            } else {
                None
            }
        };
        if let Some(vc_exe) = installer_path {
            let mut cmd = Command::new(&vc_exe);
            configure_hidden(&mut cmd);
            let _ = cmd.args(["/install", "/quiet", "/norestart"]).status();
        }
    }

    // 2. Microsoft Edge WebView2 Runtime (must exist BEFORE tauri::Builder::default())
    if !is_webview2_installed() {
        let bundled_wv2_offline = prereqs_dir
            .as_ref()
            .map(|d| d.join("MicrosoftEdgeWebView2RuntimeInstallerX64.exe"))
            .filter(|p| p.is_file());
        let bundled_wv2_boot = prereqs_dir
            .as_ref()
            .map(|d| d.join("MicrosoftEdgeWebview2Setup.exe"))
            .filter(|p| p.is_file());

        let installer_path = if let Some(p) = bundled_wv2_offline {
            Some(p)
        } else if let Some(p) = bundled_wv2_boot {
            Some(p)
        } else {
            let dl_target = temp_dir.join("MicrosoftEdgeWebview2Setup.exe");
            if download_file_windows("https://go.microsoft.com/fwlink/p/?LinkId=2124703", &dl_target) {
                Some(dl_target)
            } else {
                None
            }
        };
        if let Some(wv2_exe) = installer_path {
            let mut cmd = Command::new(&wv2_exe);
            configure_hidden(&mut cmd);
            let _ = cmd.args(["/silent", "/install"]).status();
        }
    }
}

fn choose_venv_dir(suite_root: &Path) -> PathBuf {
    if let Ok(explicit) = std::env::var("UV_PROJECT_ENVIRONMENT") {
        if !explicit.trim().is_empty() {
            return PathBuf::from(explicit);
        }
    }
    let s = suite_root.to_string_lossy().to_lowercase();
    let needs_localappdata = s.contains("\\onedrive")
        || s.contains("\\dropbox")
        || s.contains("\\google drive")
        || s.contains("\\iclouddrive")
        || s.contains("\\program files");
    if needs_localappdata {
        if let Ok(lad) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(lad).join("hullres").join(".venv");
        }
    }
    suite_root.join(".venv")
}

fn venv_python(venv_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        venv_dir.join("bin").join("python")
    }
}

fn is_reparse_or_symlink(path: &Path) -> bool {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return true;
        }
        #[cfg(target_os = "windows")]
        {
            if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return true;
            }
        }
    }
    false
}

fn find_bundled_python_exe(suite_root: &Path) -> Option<PathBuf> {
    let py_root = suite_root.join("tools").join("python");
    if !py_root.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(&py_root).ok()?;
    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if is_reparse_or_symlink(&p) || !p.is_dir() {
            continue;
        }
        let exe = if cfg!(target_os = "windows") {
            p.join("python.exe")
        } else {
            p.join("bin").join("python3")
        };
        if exe.is_file() {
            candidates.push(exe);
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

fn seed_app_local_crt_dlls(suite_root: &Path, venv_dir: &Path) {
    #[cfg(target_os = "windows")]
    {
        let crt_dir = suite_root.join("tools").join("prereqs").join("crt_x64");
        let scripts_dir = venv_dir.join("Scripts");
        if crt_dir.is_dir() && scripts_dir.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&crt_dir) {
                for entry in entries.flatten() {
                    let src = entry.path();
                    if src.extension().and_then(|e| e.to_str()).map(|s| s.eq_ignore_ascii_case("dll")).unwrap_or(false) {
                        if let Some(fname) = src.file_name() {
                            let dst = scripts_dir.join(fname);
                            if !dst.is_file() {
                                let _ = std::fs::copy(&src, &dst);
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (suite_root, venv_dir);
    }
}

fn check_python_ready(py_exe: &Path, suite_root: &Path) -> bool {
    if !py_exe.is_file() {
        return false;
    }
    let mut cmd = Command::new(py_exe);
    configure_hidden(&mut cmd);
    cmd.current_dir(suite_root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONPATH", suite_root)
        .args([
            "-c",
            "import importlib.util as util,sys; sys.exit(int(any(util.find_spec(name) is None for name in 'hullres hullres_api propforge fastapi uvicorn websockets webview numpy scipy numba trimesh cadquery pyvista vtk jax fidgetpy usd_brep manifold3d rhino3dm geomdl pymoo openpyxl psutil qtpy'.split())))",
        ]);
    match cmd.status() {
        Ok(st) => st.success(),
        Err(_) => false,
    }
}

fn find_or_bootstrap_uv(app: &AppHandle, suite_root: &Path) -> Result<PathBuf, String> {
    let exe_name = if cfg!(target_os = "windows") { "uv.exe" } else { "uv" };
    let bundled = suite_root.join("tools").join("bin").join(exe_name);
    if bundled.is_file() {
        return Ok(bundled);
    }

    if let Ok(up) = std::env::var("USERPROFILE") {
        let cand = PathBuf::from(&up).join(".local").join("bin").join(exe_name);
        if cand.is_file() {
            return Ok(cand);
        }
        let cargo_cand = PathBuf::from(&up).join(".cargo").join("bin").join(exe_name);
        if cargo_cand.is_file() {
            return Ok(cargo_cand);
        }
    }

    if let Ok(lad) = std::env::var("LOCALAPPDATA") {
        let cached = PathBuf::from(&lad).join("hullres").join("bin").join(exe_name);
        if cached.is_file() {
            return Ok(cached);
        }

        #[cfg(target_os = "windows")]
        {
            emit_step(app, "First-time setup: downloading standalone uv environment manager…");
            let bin_dir = PathBuf::from(&lad).join("hullres").join("bin");
            let _ = std::fs::create_dir_all(&bin_dir);
            let zip_path = bin_dir.join("uv.zip");
            if download_file_windows(
                "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
                &zip_path,
            ) {
                let mut tar_cmd = Command::new("tar.exe");
                configure_hidden(&mut tar_cmd);
                let _ = tar_cmd
                    .args(["-xf", &zip_path.to_string_lossy(), "-C", &bin_dir.to_string_lossy()])
                    .status();
                if !cached.is_file() {
                    let ps_expand = format!(
                        "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                        zip_path.to_string_lossy().replace('\'', "''"),
                        bin_dir.to_string_lossy().replace('\'', "''")
                    );
                    let mut ps = Command::new("powershell.exe");
                    configure_hidden(&mut ps);
                    let _ = ps
                        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps_expand])
                        .status();
                }
                let _ = std::fs::remove_file(&zip_path);
                if cached.is_file() {
                    return Ok(cached);
                }
            }
        }
    }

    Ok(PathBuf::from(exe_name))
}

fn count_valid_wheels(dir: &Path) -> usize {
    if !dir.is_dir() {
        return 0;
    }
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .filter(|e| {
                    let p = e.path();
                    p.extension().and_then(|x| x.to_str()).map(|s| s.eq_ignore_ascii_case("whl")).unwrap_or(false)
                        && p.metadata().map(|m| m.len() > 100).unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

fn run_hidden_streaming(app: &AppHandle, mut cmd: Command, err_label: &str) -> Result<(), String> {
    configure_hidden(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start {}: {}", err_label, e))?;

    let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let out_handle = child.stdout.take().map(|stdout| {
        let app_clone = app.clone();
        let cap_clone = Arc::clone(&captured);
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    let msg = trimmed.to_string();
                    if let Ok(mut buf) = cap_clone.lock() {
                        if buf.len() >= 30 {
                            buf.remove(0);
                        }
                        buf.push(msg.clone());
                    }
                    emit_step(&app_clone, msg);
                }
            }
        })
    });

    let err_handle = child.stderr.take().map(|stderr| {
        let app_clone = app.clone();
        let cap_clone = Arc::clone(&captured);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    let msg = trimmed.to_string();
                    if let Ok(mut buf) = cap_clone.lock() {
                        if buf.len() >= 30 {
                            buf.remove(0);
                        }
                        buf.push(msg.clone());
                    }
                    emit_step(&app_clone, msg);
                }
            }
        })
    });

    let status = child.wait().map_err(|e| format!("{} interrupted: {}", err_label, e))?;
    if let Some(h) = out_handle {
        let _ = h.join();
    }
    if let Some(h) = err_handle {
        let _ = h.join();
    }
    if status.success() {
        Ok(())
    } else {
        let tail = captured
            .lock()
            .map(|v| v.join("\n"))
            .unwrap_or_default();
        if tail.is_empty() {
            Err(format!("{} exited with status {}.", err_label, status))
        } else {
            Err(format!("{} exited with status {}:\n{}", err_label, status, tail))
        }
    }
}

fn run_uv_provision(app: &AppHandle, uv_bin: &Path, suite_root: &Path, venv_dir: &Path) -> Result<(), String> {
    let wheels_dir = suite_root.join("wheels");
    let vendor_wheels_dir = suite_root.join("tools").join("vendor_wheels");
    let wheel_count = count_valid_wheels(&wheels_dir);
    let has_full_offline_wheelhouse = wheel_count >= 80;
    let bundled_py = find_bundled_python_exe(suite_root);

    emit_step(
        app,
        if has_full_offline_wheelhouse {
            format!("First-time setup: installing {} verified packages from local air-gapped wheelhouse…", wheel_count)
        } else {
            "First-time setup: downloading Python 3.12 & Maritime CAE packages online (one-time)…".to_string()
        },
    );

    // Zero-cache 100% air-gapped offline installer (works on brand-new PCs with empty UV_CACHE_DIR & zero internet)
    let run_offline_airgap = || -> Result<(), String> {
        let py_exe = venv_python(venv_dir);
        if !py_exe.is_file() {
            let mut vcmd = Command::new(uv_bin);
            vcmd.current_dir(suite_root)
                .env("PYTHONUTF8", "1")
                .env("UV_PROJECT_ENVIRONMENT", venv_dir)
                .arg("venv");
            if let Some(ref bp) = bundled_py {
                vcmd.args(["--python", &bp.to_string_lossy()]);
            } else {
                vcmd.args(["--python", "3.12", "--no-python-downloads"]);
            }
            vcmd.arg(venv_dir);
            run_hidden_streaming(app, vcmd, "uv venv (offline)")?;
        }

        let mut bcmd = Command::new(uv_bin);
        bcmd.current_dir(suite_root)
            .env("PYTHONUTF8", "1")
            .env("UV_PROJECT_ENVIRONMENT", venv_dir)
            .args([
                "pip",
                "install",
                "--python",
                &py_exe.to_string_lossy(),
                "--offline",
                "--no-index",
                "--find-links",
                &wheels_dir.to_string_lossy(),
                "setuptools",
                "wheel",
            ]);
        run_hidden_streaming(app, bcmd, "uv pip install build backend (offline)")?;

        let mut icmd = Command::new(uv_bin);
        icmd.current_dir(suite_root)
            .env("PYTHONUTF8", "1")
            .env("UV_PROJECT_ENVIRONMENT", venv_dir)
            .args([
                "pip",
                "install",
                "--python",
                &py_exe.to_string_lossy(),
                "--offline",
                "--no-index",
                "--no-build-isolation",
                "--find-links",
                &wheels_dir.to_string_lossy(),
            ]);
        if vendor_wheels_dir.is_dir() {
            icmd.args(["--find-links", &vendor_wheels_dir.to_string_lossy()]);
        }
        icmd.args(["-e", ".[gui,studio,ansys,cad,test]"]);
        run_hidden_streaming(app, icmd, "uv pip install suite (offline)")
    };

    let run_online_sync = || -> Result<(), String> {
        let mut cmd = Command::new(uv_bin);
        cmd.current_dir(suite_root)
            .env("PYTHONUTF8", "1")
            .env("UV_PROJECT_ENVIRONMENT", venv_dir)
            .args(["sync", "--all-extras"]);

        if let Some(ref py_exe) = bundled_py {
            cmd.args(["--python", &py_exe.to_string_lossy()]);
        } else {
            if let Ok(lad) = std::env::var("LOCALAPPDATA") {
                let py_cache = PathBuf::from(lad).join("hullres").join("python");
                let _ = std::fs::create_dir_all(&py_cache);
                cmd.env("UV_PYTHON_INSTALL_DIR", &py_cache);
            }
            cmd.args(["--python", "3.12"]);
        }

        if vendor_wheels_dir.is_dir() {
            cmd.args(["--find-links", &vendor_wheels_dir.to_string_lossy()]);
        }
        if wheel_count > 0 {
            cmd.args(["--find-links", &wheels_dir.to_string_lossy()]);
        }
        run_hidden_streaming(app, cmd, "uv sync (online)")
    };

    if has_full_offline_wheelhouse {
        run_offline_airgap().map_err(|detail| {
            format!(
                "Offline setup failed. Check the wheelhouse and Python runtime. No online packages were installed.\n{}",
                detail
            )
        })?;
    } else {
        run_online_sync().map_err(|detail| {
            format!(
                "Online package installation failed during first-run setup. Check internet connection/proxy or include the full .\\wheels air-gapped folder.\n{}",
                detail
            )
        })?;
    }

    seed_app_local_crt_dlls(suite_root, venv_dir);
    Ok(())
}

fn find_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("Failed to bind local port: {}", e))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    drop(listener);
    Ok(port)
}

fn http_health_ok(port: u16) -> bool {
    let addr = format!("127.0.0.1:{}", port);
    if let Ok(mut stream) = TcpStream::connect_timeout(&addr.parse().unwrap(), Duration::from_millis(450)) {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
        let req = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            port
        );
        if stream.write_all(req.as_bytes()).is_ok() {
            let mut resp = String::new();
            let _ = stream.read_to_string(&mut resp);
            return resp.contains("200 OK") && resp.contains("\"ok\"");
        }
    }
    false
}

#[tauri::command]
async fn ensure_sidecar_ready(app: AppHandle) -> Result<u16, String> {
    let app_handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let state = app_handle.state::<SidecarState>();
        let _guard = state.init_lock.lock().map_err(|e| e.to_string())?;

        if let Some(existing_port) = *state.port.lock().map_err(|e| e.to_string())? {
            if http_health_ok(existing_port) {
                return Ok(existing_port);
            }
        }
        *state.port.lock().map_err(|e| e.to_string())? = None;
        if let Some(mut stale_child) = state.child.lock().map_err(|e| e.to_string())?.take() {
            kill_child_tree(&mut stale_child);
        }

        let suite_root = discover_suite_root()?;
        let venv_dir = choose_venv_dir(&suite_root);
        let py_exe = venv_python(&venv_dir);

        seed_app_local_crt_dlls(&suite_root, &venv_dir);

        emit_step(&app_handle, format!("Checking workstation Python environment at {}…", venv_dir.display()));
        let provisioning = !check_python_ready(&py_exe, &suite_root);
        if provisioning {
            let uv_bin = find_or_bootstrap_uv(&app_handle, &suite_root)?;
            run_uv_provision(&app_handle, &uv_bin, &suite_root, &venv_dir)?;
            if !check_python_ready(&py_exe, &suite_root) {
                return Err("Python environment verification failed after provisioning. Check the setup messages and the workstation prerequisites in START_HERE.md.".to_string());
            }
            let _ = std::fs::write(venv_dir.join(".hullres_studio_v040_ready"), b"ok\n");
        }

        let port = find_free_port()?;
        emit_step(&app_handle, format!("Starting local Maritime Hydrodynamics & PropForge engine (127.0.0.1:{})…", port));

        let mut sidecar = Command::new(&py_exe);
        configure_hidden(&mut sidecar);
        sidecar
            .current_dir(&suite_root)
            .env("PYTHONUTF8", "1")
            .env("PYTHONPATH", &suite_root)
            .env("UV_PROJECT_ENVIRONMENT", &venv_dir)
            .env("HULLRES_TAURI", "1")
            .args([
                "-m",
                "hullres_api.server",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = sidecar
            .spawn()
            .map_err(|e| format!("Could not launch hullres_api sidecar: {}", e))?;

        #[cfg(target_os = "windows")]
        if let Some(ref job) = state.job {
            let _ = job.assign(&child);
        }

        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail_clone = Arc::clone(&stderr_tail);
            std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut buf) = tail_clone.lock() {
                        if buf.len() >= 25 {
                            buf.remove(0);
                        }
                        buf.push(line);
                    }
                }
            });
        }

        let prev_child = state.child.lock().map_err(|e| e.to_string())?.replace(child);
        if let Some(mut prev) = prev_child {
            kill_child_tree(&mut prev);
        }

        // A cold wheel installation can require several minutes of first imports.
        // Keep normal launches bounded separately. A crashed process still fails immediately.
        let startup_limit = if provisioning { 360 } else { 120 };
        let mut next_progress = 15;
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(startup_limit) {
            let elapsed = t0.elapsed().as_secs();
            if elapsed >= next_progress {
                let stage = if provisioning { "Preparing engineering libraries for first use" }
                            else { "Starting the local engineering service" };
                emit_step(&app_handle, format!("{stage}… {elapsed} s elapsed"));
                next_progress = elapsed + 15;
            }
            if http_health_ok(port) {
                *state.port.lock().map_err(|e| e.to_string())? = Some(port);
                emit_step(&app_handle, "Engine online. Loading 6-Stage Adriti Maritime Studio workspace…");
                return Ok(port);
            }
            let exited = if let Ok(mut guard) = state.child.lock() {
                if let Some(ref mut c) = *guard {
                    if let Ok(Some(exit_status)) = c.try_wait() {
                        guard.take().map(|dead| (exit_status, dead))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((exit_status, mut dead)) = exited {
                kill_child_tree(&mut dead);
                let err_msg = stderr_tail
                    .lock()
                    .map(|v| v.join("\n"))
                    .unwrap_or_default();
                return Err(format!(
                    "Local FastAPI sidecar exited unexpectedly ({}).\n{}",
                    exit_status, err_msg
                ));
            }
            std::thread::sleep(Duration::from_millis(200));
        }

        if let Some(mut child) = state.child.lock().map_err(|e| e.to_string())?.take() {
            kill_child_tree(&mut child);
        }
        let err_msg = stderr_tail
            .lock()
            .map(|v| v.join("\n"))
            .unwrap_or_default();
        Err(format!(
            "The engineering service did not respond within {startup_limit} seconds. Check available memory and the setup messages, then retry.\n{}",
            err_msg
        ))
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    #[cfg(target_os = "windows")]
    ensure_windows_system_prereqs_before_gui();

    let app = tauri::Builder::default()
        .manage(SidecarState {
            port: Mutex::new(None),
            child: Mutex::new(None),
            init_lock: Mutex::new(()),
            #[cfg(target_os = "windows")]
            job: win_job::JobObject::new_kill_on_close(),
        })
        .invoke_handler(tauri::generate_handler![ensure_sidecar_ready])
        .build(tauri::generate_context!())
        .expect("error while building Adriti Maritime Studio Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            let state = app_handle.state::<SidecarState>();
            let child_opt = state.child.lock().ok().and_then(|mut guard| guard.take());
            if let Some(mut child) = child_opt {
                kill_child_tree(&mut child);
            }
        }
    });
}
