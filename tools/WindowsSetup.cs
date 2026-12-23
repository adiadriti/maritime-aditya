// Build with build_installer.py. Payload stays beside Setup to support ZIP64 archives.
using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Threading.Tasks;
using System.Windows.Forms;
[assembly:AssemblyTitle("Adriti Maritime Studio Setup")]
[assembly:AssemblyProduct("Adriti Maritime Studio")]
[assembly:AssemblyVersion("@VERSION@.0")]

internal sealed class Setup : Form {
    const string Archive = "@FILE@", Digest = "@DIGEST@", Release = "@VERSION@", Profile = "@MODE@";
    const string Prefix = "MaritimeStudio/", App = "Adriti_Maritime_Studio.exe";
    readonly Button start = new Button();
    readonly Label status = new Label();
    readonly ProgressBar bar = new ProgressBar();
    readonly CheckBox shortcut = new CheckBox();
    readonly string target = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                           "Adriti", "Studio", Release, Profile);
    bool busy, done;

    static bool IsDirectoryEntry(ZipArchiveEntry e) {
        return e.FullName.EndsWith("/", StringComparison.Ordinal) && e.Length == 0;
    }

    static string Relative(ZipArchiveEntry e) {
        var path = e.FullName;
        if (!path.StartsWith(Prefix, StringComparison.Ordinal) || path.Contains("\\"))
            throw new InvalidDataException("Unexpected archive root.");
        var sub = path.Substring(Prefix.Length);
        if (IsDirectoryEntry(e)) {
            if (sub.Length == 0) return "";
            sub = sub.Substring(0, sub.Length - 1);
        }
        var names = sub.Split('/');
        foreach (string s in names) {
            if (s.Length == 0 || s.EndsWith(".") || s.EndsWith(" ") ||
                s.IndexOfAny(Path.GetInvalidFileNameChars()) != -1 ||
                System.Text.RegularExpressions.Regex.IsMatch(s, @"^(CON|NUL|PRN|AUX|LPT\d|COM\d)(\.|$)",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase))
                throw new InvalidDataException("Invalid filename in archive.");
        }
        return String.Join("\\", names);
    }

    static void Install(string dest, Action<int,string> report) {
        var src = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, Archive);
        if (!File.Exists(src)) throw new FileNotFoundException("Put " + Archive + " beside Setup.");
        using (var file = File.Open(src, FileMode.Open, FileAccess.Read, FileShare.Read)) {
            report(0, "Checking the archive SHA-256…");
            using (var hash = SHA256.Create()) {
                var value = BitConverter.ToString(hash.ComputeHash(file)).Replace("-", "");
                if (value != Digest) throw new InvalidDataException("Archive checksum failed. Get the matching ZIP and retry.");
            }
            file.Position = 0;
            using (var zip = new ZipArchive(file, ZipArchiveMode.Read)) {
                var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                var seenFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                long total = 0;
                int longest = 0;
                foreach (var e in zip.Entries) {
                    bool isDir = IsDirectoryEntry(e);
                    string rel = Relative(e);
                    if (!seen.Add(rel)) throw new InvalidDataException("Duplicate archive path.");
                    if (!isDir) seenFiles.Add(rel);
                    longest = Math.Max(longest, rel.Length);
                    total = checked(total + e.Length);
                }
                if (!seenFiles.Contains(App) || !seenFiles.Contains("START_HERE.md") || !seenFiles.Contains("hullres_api\\server.py"))
                    throw new InvalidDataException("Incomplete application.");
                if (dest == null) return;
                dest = Path.GetFullPath(dest);
                if (Directory.Exists(dest) || File.Exists(dest))
                    throw new IOException("Already present. Open the existing installation or move it before reinstalling.");
                string stage = dest + "-" + Guid.NewGuid().ToString("N").Substring(0, 10);
                if (stage.Length + longest > 245) throw new IOException("Path too long. Extract manually to a shorter location.");
                if (new DriveInfo(Path.GetPathRoot(dest)).AvailableFreeSpace < total + 2500000000L)
                    throw new IOException("Allow " + Math.Ceiling(total / 1e9 + 2.5) + " GB on the installation drive for files and setup.");
                try {
                    Directory.CreateDirectory(stage);
                    long offset = 0;
                    int last = 0;
                    foreach (var e in zip.Entries) {
                        bool isDir = IsDirectoryEntry(e);
                        string rel = Relative(e);
                        if (isDir) {
                            if (rel.Length > 0) Directory.CreateDirectory(Path.Combine(stage, rel));
                            continue;
                        }
                        var path = Path.Combine(stage, rel);
                        Directory.CreateDirectory(Path.GetDirectoryName(path));
                        using (var input = e.Open())
                        using (var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
                            input.CopyTo(output, 262144);
                            if (output.Length != e.Length) throw new InvalidDataException("Incomplete file.");
                        }
                        offset += e.Length;
                        int p = total > 0 ? (int)(5 + 94 * offset / total) : 99;
                        if (p != last) report(last = p, "Installing files   " + p + "%");
                    }
                    Directory.Move(stage, dest);
                } catch {
                    try {
                        if (Directory.Exists(stage)) Directory.Delete(stage, true);
                    } catch {}
                    throw;
                }
                report(100, "Ready. Open START_HERE.md for the demo walkthrough.");
            }
        }
    }

    static void Shortcut(string path) {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        string dir = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        dynamic link = shell.CreateShortcut(Path.Combine(dir, "Adriti Maritime Studio " + Release + " " + Profile + ".lnk"));
        link.TargetPath = Path.Combine(path, App);
        link.WorkingDirectory = path;
        link.Save();
    }
    Label AddText(string text, int y, int height, float size, Color color) {
        var label = new Label { Text = text, ForeColor = color, Left = 30, Top = y,
            Width = 530, Height = height, Font = new Font("Segoe UI", size) };
        Controls.Add(label);
        return label;
    }
    Setup() {
        Text = "Adriti Maritime Studio Setup";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        BackColor = Color.FromArgb(29, 37, 47);
        ForeColor = Color.White;
        Font = new Font("Segoe UI", 10);
        ClientSize = new Size(590, 368);
        AddText("ENGINEERING PREVIEW    /    " + Release + "    /    " + Profile.ToUpperInvariant(), 26, 26, 9, Color.LightSkyBlue);
        AddText("Adriti Maritime Studio", 52, 54, 22, Color.White);
        AddText("Install for this Windows account", 116, 24, 11, Color.White);
        AddText(target, 144, 44, 9, Color.LightSteelBlue);
        shortcut.SetBounds(32, 188, 496, 26);
        shortcut.Text = "Add a Start menu shortcut";
        shortcut.Checked = true;
        bar.SetBounds(32, 235, 526, 5);
        status = AddText(Profile == "offline" ? "Includes Python, dependencies and archived demos." :
                                                "First launch needs internet access.", 251, 40, 9, Color.LightSteelBlue);
        start.SetBounds(397, 300, 160, 40);
        start.FlatStyle = FlatStyle.Flat;
        start.FlatAppearance.BorderSize = 0;
        start.BackColor = Color.FromArgb(32, 100, 181);
        start.Text = "Install";
        start.Click += Run;
        Controls.AddRange(new Control[] {start, bar, shortcut});
        AcceptButton = start;
        FormClosing += delegate(object sender, FormClosingEventArgs e) { if (busy) e.Cancel = true; };
    }
    async void Run(object sender, EventArgs args) {
        if (done) { System.Diagnostics.Process.Start(target); Close(); return; }
        busy = true;
        start.Enabled = shortcut.Enabled = false;
        try {
            await Task.Run(() => Install(target, (p,msg) => BeginInvoke((Action)(() => {bar.Value=p; status.Text=msg;}))));
            done = true;
            start.Text = "Open folder";
            if (shortcut.Checked) {
                try { Shortcut(target); }
                catch { status.Text = "Installed. Windows could not create the shortcut."; }
            }
        } catch (Exception e) {
            MessageBox.Show(this, e.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
            status.Text = "Setup did not complete. Check the archive and available disk space.";
        } finally {
            busy = false;
            start.Enabled = true;
            shortcut.Enabled = !done;
        }
    }

    [STAThread]
    static int Main(string[] args) {
        if (args.Length > 0) {
            try {
                if (args.Length == 1 && args[0] == "--verify") Install(null, (p,msg) => {});
                else if (args.Length == 2 && args[0] == "--install-test") Install(args[1], (p,msg) => {});
                else return 2;
                return 0;
            } catch (InvalidDataException) { return 3; }
              catch (Exception e) { Console.Error.WriteLine(e.Message); return 4; }
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Setup());
        return 0;
    }
}
