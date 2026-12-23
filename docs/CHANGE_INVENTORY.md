# Engineering preview source inventory

This comparison uses the adjacent 0.40 demo pack. It counts first-party code and build scripts by directory. It omits packaged dependencies, generated frontend assets, large numerical files, release archives and documentation. A file count does not measure manual review or test coverage.

| Directory | Files |
| --- | ---: |
| hullres | 115 |
| hullres_api | 14 |
| hullres_desktop | 34 |
| hullres_gui | 71 |
| propforge | 50 |
| root | 7 |
| tests | 134 |
| tools | 24 |

Of 449 source and build files compared, 87 were added or changed. SHA-256 is for the current file. Line-ending-only differences are ignored when identifying changes.

| Source | Change | SHA-256 |
| --- | --- | --- |
| [hullres/__init__.py](../hullres/__init__.py) | Updated | `f7125d1ec3411014348b1d4095985b90d3e80370c383203b4db3609d4f8bbc07` |
| [hullres/ansys_compat.py](../hullres/ansys_compat.py) | Updated | `2861e2f70692ff8b39ddafc5b64cef1d92c4735a9d97e8a25e31e6b40bb480b0` |
| [hullres/blade/__init__.py](../hullres/blade/__init__.py) | Updated | `3b8ba069fbdce5e869cb6a6faa49e67628cbbe937a004874d287419a9bfcd8c3` |
| [hullres/blade/bem3d.py](../hullres/blade/bem3d.py) | Updated | `4deb3db8186b1cec3a582e3c837a8f1b1d087fe92f208d1d082a8d4d88be31f2` |
| [hullres/blade/cavitation_urn.py](../hullres/blade/cavitation_urn.py) | Updated | `7504f636d577689ac59ae907f4511092a5f3ced4eff1292f863ea028a5f40025` |
| [hullres/blade/client_propeller.py](../hullres/blade/client_propeller.py) | Updated | `20b9906af010ce080ab6d0b4457832af5565771d17a36bd4797dc819ae25c35f` |
| [hullres/blade/design_checks.py](../hullres/blade/design_checks.py) | Updated | `ae1b850c1aca4206aaefdb6e9be950bd74e7f9ad2f8f339474c58a02c8e33d7d` |
| [hullres/blade/dossier.py](../hullres/blade/dossier.py) | Updated | `8fc950e495b59eb0f514bec919f9fe91cf7b4c0d59e9e4c57f9f706eb1f70574` |
| [hullres/blade/loop.py](../hullres/blade/loop.py) | Updated | `a11d2d0587c6fc744eee710fb08a0e0f1abe37173eb37ff268013f3c85d6d0c3` |
| [hullres/blade/openwater_comparison.py](../hullres/blade/openwater_comparison.py) | Updated | `4b29311c230c5f4440d04628d1d03e5231b53147f4309775be5e3c8c9ad3c04c` |
| [hullres/blade/strength.py](../hullres/blade/strength.py) | Updated | `28531f2a103c83608d098eb37a4788cd400fdff8a9a624d44440d3fba8d129cd` |
| [hullres/blade/wake_scaling.py](../hullres/blade/wake_scaling.py) | Updated | `430af112f33afc99343439e20c370ec29f6d47a8c57ebc95a1cf74b057111b4c` |
| [hullres/exploration.py](../hullres/exploration.py) | Added | `72c442ccdca47ebecc2037f86e3d266cf32b93d5ac6562aad830fd4b0f1e8e98` |
| [hullres/fossen.py](../hullres/fossen.py) | Updated | `d9431b082ec513c12a2ef1bde53657c3813100406018b4c4020a84de632ea089` |
| [hullres/hullcheck.py](../hullres/hullcheck.py) | Updated | `13d3833ffa2432a2838842271c9f31cd9796d2b15f8969452e7e5ffe77d1a467` |
| [hullres/meshview.py](../hullres/meshview.py) | Updated | `826931ebe4a25e6932091880250375c5335a93bb960744671bbd58e54686ffa7` |
| [hullres/powering.py](../hullres/powering.py) | Updated | `77305bc84383d83760ccb8bff512e2108d27bdfae8e720cb4af659088cd3adee` |
| [hullres/propdesign.py](../hullres/propdesign.py) | Updated | `8436b8687baa9e214abe502e6b208384a25d227b3f5dc0eca9e41e0219b9ae00` |
| [hullres/propeller.py](../hullres/propeller.py) | Updated | `1c4031457098119c8612da9b2a7087c613df3465a4841c1c4e2a92ea29316ba0` |
| [hullres/report_html.py](../hullres/report_html.py) | Updated | `9453999835c35cd577a5617e2da43e31ed3fdafb9c14d24b640bf8e8a0fa59b9` |
| [hullres/report_pdf.py](../hullres/report_pdf.py) | Updated | `d716d727b44026f5c8fa22e4185500184b4c279256b496a652308fd4a5570c1a` |
| [hullres/report_pptx.py](../hullres/report_pptx.py) | Updated | `30b08f8759c1f3ca958b6a9e321aabc954949bcfb1933a33a2b791b58767c222` |
| [hullres/report_three_layer.py](../hullres/report_three_layer.py) | Updated | `e80f6c3170284fab9156f2f12ac919df3e96382f54ce9d2c70820f05dc00e603` |
| [hullres/run_provenance.py](../hullres/run_provenance.py) | Added | `e0ded969e669a782b3cdf6ca205208eced257a52e78c380f18ae7b961d6b1446` |
| [hullres/runqueue.py](../hullres/runqueue.py) | Updated | `602f9d914d946d9fd5301427e4a8b917d06f6b7d8bfde789a7d8b6602aa6fe78` |
| [hullres/seakeeping.py](../hullres/seakeeping.py) | Updated | `b4501e0e9c3d2e9a3437b431ba16206369c07e9fa8528194db5d8022d37e8a19` |
| [hullres/solver_pyfluent.py](../hullres/solver_pyfluent.py) | Updated | `79a04911dd62ac3b7d2f65022073e87081aef280febf95acdf5814670b11b84e` |
| [hullres/stability.py](../hullres/stability.py) | Updated | `15ba4b4035da4adabee93b505409267a4817887a905774ebdcb0c188e168f97c` |
| [hullres/study_report.py](../hullres/study_report.py) | Updated | `f2e2f0a10681b6d99f73631a386ae421e8135537a904bc73b43acad0205b750c` |
| [hullres/validation_suite.py](../hullres/validation_suite.py) | Updated | `0e62828f4b86dc30b704d0d8220520391cf49b3b2aba0e4a4736b943699a058b` |
| [hullres_api/__init__.py](../hullres_api/__init__.py) | Updated | `1943474c56928fe68f8c883ae13646c3306b4d15c6b7a5df528db4ce623e8006` |
| [hullres_api/commercial_benchmarks.py](../hullres_api/commercial_benchmarks.py) | Updated | `49c33b00651db746cd9096e05b3a247093f2cec924b9a9237c81f340dafaf12d` |
| [hullres_api/desktop_security.py](../hullres_api/desktop_security.py) | Added | `3599947ef6e2c85a10593ec727205dd53f9f3b071e8ccb3eaba74c4114389fd8` |
| [hullres_api/job_control.py](../hullres_api/job_control.py) | Added | `32130121633822cac610e2afd260acc6f699f65b0a5bf0907b0b85176f4f02e0` |
| [hullres_api/project_archive.py](../hullres_api/project_archive.py) | Updated | `667f571d4e6ba12258d46335c304fc195cd24f51e0eb4dfa1e8f1b376dd5a016` |
| [hullres_api/server.py](../hullres_api/server.py) | Updated | `892266b632d7fc25058eb0f836b6031ba5328c19f2bcfb9e8ac49f6f63e2cb0c` |
| [hullres_api/session.py](../hullres_api/session.py) | Updated | `cf4eea7de7a378fb732ed0aaafb7e419fc2f32d1783dc56149ec443872bff30c` |
| [hullres_api/studio_router.py](../hullres_api/studio_router.py) | Added | `cef2833d560efa77a7f43e11a35dbb3e9a57d1081d33c702bf8829acb4f0c191` |
| [hullres_api/unified_report.py](../hullres_api/unified_report.py) | Updated | `2205100097f56dfd4189b15ec818934ff0c273535a1ce3c4b9e9b6356ea6ff18` |
| [hullres_desktop/desktop-smoke.cjs](../hullres_desktop/desktop-smoke.cjs) | Added | `c0be34ca5603668182487a14d446d4aa3702c8313af00f64eaeb3b6493a5bf14` |
| [hullres_desktop/src/api/client.ts](../hullres_desktop/src/api/client.ts) | Updated | `7f83fa7e5bfcbbc77ce0903c659248890ccbb9c2bdcbae710eb9bdc46436e019` |
| [hullres_desktop/src/App.tsx](../hullres_desktop/src/App.tsx) | Updated | `18a005d78e0b52687269387172d700123b18d941c53dc026a731813865276fed` |
| [hullres_desktop/src/components/BottomBarAndModals.tsx](../hullres_desktop/src/components/BottomBarAndModals.tsx) | Updated | `a51c26ead9b09cfaf2d65bd0cba83f22d5b62f91fe90816360249d9d05baacfb` |
| [hullres_desktop/src/components/GuidedWizard.tsx](../hullres_desktop/src/components/GuidedWizard.tsx) | Updated | `c095a28922a344d7b59b9791060c0d44a95fdafbc0bdd4ef8da24f1598a2e11d` |
| [hullres_desktop/src/components/HelpSidebar.tsx](../hullres_desktop/src/components/HelpSidebar.tsx) | Updated | `61cc99f0d6ce71b152dc520ddf67279595ec8d792a68a7735f2860c6c698b448` |
| [hullres_desktop/src/components/Research.tsx](../hullres_desktop/src/components/Research.tsx) | Added | `8737bd09e506fa48a7f8d8f83988ba0d83e0566f6bb5805244f007abc1a1f6d9` |
| [hullres_desktop/src/components/studios/CommercialCards.tsx](../hullres_desktop/src/components/studios/CommercialCards.tsx) | Updated | `390af1621d0328872044fc96ea0b001819109c855bfcbb4e84614246cdf32e52` |
| [hullres_desktop/src/components/studios/FossenDynamicsPanel.tsx](../hullres_desktop/src/components/studios/FossenDynamicsPanel.tsx) | Updated | `8677bb6f6b86ca36262d4495b29fa9f644236bbbebf571913802d52cfb2ad2f3` |
| [hullres_desktop/src/components/studios/HullDomainStudio.tsx](../hullres_desktop/src/components/studios/HullDomainStudio.tsx) | Updated | `bca7190629aee7a3289bd7231d2f7ae3e86c0c264c698a499f856602c16c2794` |
| [hullres_desktop/src/components/studios/LoadingConditionEditor.tsx](../hullres_desktop/src/components/studios/LoadingConditionEditor.tsx) | Added | `209eb878df0d19b877fff4128e92e1c4093ceb5a78e45fd8bc81d345bd5b8734` |
| [hullres_desktop/src/components/studios/PropulsorStudio.tsx](../hullres_desktop/src/components/studios/PropulsorStudio.tsx) | Updated | `ce0e2a1cbe9996b9634e07c57bcb2da6b7f108ae3c5a8b378c24887115cc04eb` |
| [hullres_desktop/src/components/studios/PropulsorSubComponents.tsx](../hullres_desktop/src/components/studios/PropulsorSubComponents.tsx) | Updated | `0fff996640c4d130c894f9598f230f5fdb2a6e26c65945fee7ca6edef8b169e6` |
| [hullres_desktop/src/components/studios/TowTankCfdStudio.tsx](../hullres_desktop/src/components/studios/TowTankCfdStudio.tsx) | Updated | `6bde59fb9023d5c87a31d1631dca8ea33fdaabca72ca5ba86c60ff6680041a64` |
| [hullres_desktop/src/components/TopBar.tsx](../hullres_desktop/src/components/TopBar.tsx) | Updated | `db944093ce5d4d75e14775e642439c86e62fb857ef3c7eea80e062bf543c790a` |
| [hullres_desktop/src/components/ui/Primitives.tsx](../hullres_desktop/src/components/ui/Primitives.tsx) | Updated | `eb105f80fac97532bd170800ab81fd352617999432770341bde69948fdd3763d` |
| [hullres_desktop/src/components/Viewport3D.tsx](../hullres_desktop/src/components/Viewport3D.tsx) | Updated | `5a2962cb55f82c92a9af3bbf9273cf01b2c523d9da680406b2a50d2be76f6e10` |
| [hullres_desktop/src/components/Workbench.tsx](../hullres_desktop/src/components/Workbench.tsx) | Added | `681eb51624d8efe79859742f7c66d470cacc214e7223927f6b2761777d55c6f8` |
| [hullres_desktop/src/main.tsx](../hullres_desktop/src/main.tsx) | Updated | `38649687daf86adf9c9ebfaf5bdafbe5d2ca5b71deeb34dfbe67455c0ec505ad` |
| [hullres_desktop/src/studio.css](../hullres_desktop/src/studio.css) | Added | `73198ce40e8ba8a9f9623fde42cd95710c7e8bed0dea6331cadabd6be71dded3` |
| [hullres_desktop/src/types.ts](../hullres_desktop/src/types.ts) | Updated | `3d0a85b8a5185f71434dc78571eebc4c50453ab37d5c2321a499eabe1f3df3c8` |
| [hullres_desktop/src-tauri/build.rs](../hullres_desktop/src-tauri/build.rs) | Updated | `14639238d654b0d0c4a32754f55dd5aff05dc676bd43cf919585ad4fa82caf83` |
| [hullres_desktop/src-tauri/Cargo.toml](../hullres_desktop/src-tauri/Cargo.toml) | Updated | `902cfeb7f5180bc6450ca55f398b4be8b8fc188be020f754198f824e14fda192` |
| [hullres_desktop/src-tauri/src/main.rs](../hullres_desktop/src-tauri/src/main.rs) | Updated | `74708bf8abf4b797807cf0f4738303eae2166670a8b10b7d8aa44f0810756ecc` |
| [hullres_gui/cad.py](../hullres_gui/cad.py) | Updated | `1687f8832d76bd0346bd57f0629acc0dbe1123b918a0b153dd5da1adf5331dc7` |
| [hullres_gui/cad_cache.py](../hullres_gui/cad_cache.py) | Added | `9313b620f806e9b9f9d3165c096cf722e886247b627bf2bb18790d8a57fb7e01` |
| [hullres_gui/panels/__init__.py](../hullres_gui/panels/__init__.py) | Updated | `b2bfc12a667b8b80d79b549d32a45301ea47fea3fa0c52820c8c7cd79676dce6` |
| [hullres_gui/panels/solve.py](../hullres_gui/panels/solve.py) | Updated | `361bda617067163d6aa61eb69b2feeca2e743111199b7a1aa91cb75161f4a8da` |
| [hullres_gui/scene/__init__.py](../hullres_gui/scene/__init__.py) | Updated | `330d96be4b654a0cf4086f12502e8956515091c8e14a9719ce17f27b93973032` |
| [hullres_gui/window/__init__.py](../hullres_gui/window/__init__.py) | Updated | `5baee603ecf116f7c2718941fc05c0c0a70e534d1bdeda2507c66c5c60f1eb52` |
| [Launch_Client_Demo.bat](../Launch_Client_Demo.bat) | Updated | `862e2db91c96a2135ea72dd5ac990109a1b37aa00f7a545ad27c5cb1d9a6d282` |
| [pyproject.toml](../pyproject.toml) | Updated | `c39a88fcab83b125a7977fea7d635c9ffdc3a455a6d0fa2a6edcf4e65bc5a0e2` |
| [run_hull_resistance.py](../run_hull_resistance.py) | Updated | `8a2ab139aa7f68691e191baeaa7b1c772adfdf37f8cf76028623fc3a946691cd` |
| [tests/blade/test_bem_panel_refinement.py](../tests/blade/test_bem_panel_refinement.py) | Added | `d70d130ad3233bf57edf09af809797545e3d42cf5eb1c1abb3c0759ad2b39535` |
| [tests/blade/test_engineering_evidence.py](../tests/blade/test_engineering_evidence.py) | Added | `3d68bb0a691bf70ca76111cf8d3d49c1d7c5b628f564dd15ec4480f1553c7f4a` |
| [tests/blade/test_fixed_client_rating.py](../tests/blade/test_fixed_client_rating.py) | Added | `547cf2d098eadf5ce97221834bb2223a27c1659da2f67a7d78a80b3af3dc3709` |
| [tests/test_assessment_evidence.py](../tests/test_assessment_evidence.py) | Added | `7abdc12b936cc3908649f87e9dcb0826782b26d2ce1ea49e096df13b6e62a096` |
| [tests/test_heal.py](../tests/test_heal.py) | Updated | `71a438cb6b2337e08d500d97b30ab72dc250cfdd936d68155d5238e1bd60385b` |
| [tests/test_studio_backend_integrity.py](../tests/test_studio_backend_integrity.py) | Added | `8949e13f29162cedb82073ac6e36f50a1d031ddacc55b0dfeec050011434e474` |
| [tests/test_studio_cad_cache.py](../tests/test_studio_cad_cache.py) | Added | `12246d4f44c5f559d7042f220eca8413918e5082718c06ac14d66b2843a672bf` |
| [tests/test_studio_exploration.py](../tests/test_studio_exploration.py) | Added | `681c21214920a36417dd8fa1e73206a6d751da4ca8f49487e7fde25f0b27057b` |
| [tests/test_swarm_closed_loop_autopilot_api.py](../tests/test_swarm_closed_loop_autopilot_api.py) | Updated | `83cd16d00442c7d0ae0760b1b0ac4708fe841ba2547e177094cc686db747d33d` |
| [tests/test_v027_bollard_rudder_validation_and_airgap.py](../tests/test_v027_bollard_rudder_validation_and_airgap.py) | Updated | `2fc08a21dbb89d259b537cdf361afc8c6f4969ea949618a39e2c6e36e891d157` |
| [tests/test_v034_propeller_openwater_and_behind_mrf.py](../tests/test_v034_propeller_openwater_and_behind_mrf.py) | Updated | `91b12cda5a26986a250f976dbedd76b915f37b68ed2cbc75b03818d07c2423b9` |
| [tools/build_studio.ps1](../tools/build_studio.ps1) | Added | `e332c8d6d3ab87086b7a1e51409937761dd3383640fe2fb6ffe375a062e2cfd2` |
| [tools/offline_regression.py](../tools/offline_regression.py) | Added | `979cd2519d35f275974cb9c400925a3cbc5310b54364f9aff0307b0eaa9b32a0` |
| [tools/package_studio.py](../tools/package_studio.py) | Added | `4470c742f8486da750860a62c12aa6533f7ef746afa4292bc95c24324ceca5d1` |
| [tools/verify_fluent.py](../tools/verify_fluent.py) | Added | `c3898542bc3c4aec2d999ae5c551e4203fb4eb849bc10a1e11878c6a033eab56` |
