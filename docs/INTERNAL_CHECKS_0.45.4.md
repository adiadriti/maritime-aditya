# Maritime Studio 0.45.4 · HOLD

Checked 2026-12-19T12:28:17.381245+00:00
Executable SHA-256 `5cbe455cbe1a97f59068b79b6f65df87584d3fc80dcb5f07b0a48fbd7357fe6a`

The load-error target is 5% per metric. The short device check uses a separate 1% tolerance. Neither establishes prediction uncertainty.

| Check | Result | Evidence | Engineering action |
|---|---|---|---|
| P4119 · light load | FAIL | Worst of three grids 18.733% (coarse KT). Fine grid 15.251%. | Inspect pressure loading and matched inflow conditions. |
| P4119 · grid uncertainty | REVIEW | Supported fine-grid indices for 0 of 3 metrics. | Review spacing ratios, observed order and iteration stability. |
| Ka 4-70 · bollard | PASS | Worst of three grids 4.925% (coarse KT_nozzle). Fine grid 3.166%. | Check numerical uncertainty separately. |
| 19A · grid uncertainty | REVIEW | Supported fine-grid indices for 0 of 5 metrics. | Review spacing ratios, observed order and iteration stability. |
| P4119 · other loads | PASS | Peak errors at J = 0.500 and 0.833 are 2.009% and 1.208%. | Keep the extended heavy-load and independent design-point histories separate. |
| Wigley · resistance | PASS | Maximum archived resistance coefficient error 2.379% at Fn = 0.267. | Wave shape is outside this check. |
| Fluent 2026 R1 | PASS | Executable found · PyFluent schema found. Peak CPU/GPU difference 0.2162% over five steps. | This short restart tests device consistency only. |
| Fluent 2027 R1 | MISSING | No executable · PyFluent schema found. No verified paired test. | Verify both devices on the target workstation using the same checkpoint. |
| Clean Windows installation | MISSING | A same-workstation test cannot qualify a clean machine. | Record installation, offline demo, CSV export and restart on a separate Windows image. |
| Application signature | MISSING | No trusted timestamped application signature verified. | Check the matching installer and payload separately before distribution. |

## Sensitivity to the averaging endpoint

Each row compares nine overlapping four-sample averages from the final twelve readings. The signed error uses the reference for that metric. Only the designated final four readings determine the score. These windows are correlated and provide no confidence interval.

| Case | Grid | Metric | Final error | Error range | Inside 5% |
|---|---|---|---:|---:|---:|
| P4119 | Coarse | KT | -18.733% | -18.794% to -18.733% | 0/9 |
| P4119 | Medium | KT | -15.978% | -15.978% to -15.914% | 0/9 |
| P4119 | Fine | KT | -15.251% | -15.251% to -15.210% | 0/9 |
| P4119 | Coarse | 10KQ | -9.230% | -9.253% to -9.222% | 0/9 |
| P4119 | Medium | 10KQ | -7.120% | -7.120% to -7.075% | 0/9 |
| P4119 | Fine | 10KQ | -6.435% | -6.438% to -6.405% | 0/9 |
| P4119 | Coarse | eta_0 | -12.565% | -12.608% to -12.565% | 0/9 |
| P4119 | Medium | eta_0 | -11.654% | -11.657% to -11.629% | 0/9 |
| P4119 | Fine | eta_0 | -11.541% | -11.541% to -11.517% | 0/9 |
| Ka 4-70 | Coarse | KT_rotor | +4.718% | +4.496% to +4.718% | 9/9 |
| Ka 4-70 | Medium | KT_rotor | +3.817% | +3.798% to +3.829% | 9/9 |
| Ka 4-70 | Fine | KT_rotor | +3.166% | +3.059% to +3.171% | 9/9 |
| Ka 4-70 | Coarse | KT_nozzle | -4.925% | -5.067% to -4.925% | 5/9 |
| Ka 4-70 | Medium | KT_nozzle | -2.783% | -3.023% to -2.783% | 9/9 |
| Ka 4-70 | Fine | KT_nozzle | -2.316% | -2.502% to -2.316% | 9/9 |
| Ka 4-70 | Coarse | KT_total | -0.213% | -0.395% to -0.213% | 9/9 |
| Ka 4-70 | Medium | KT_total | +0.442% | +0.325% to +0.442% | 9/9 |
| Ka 4-70 | Fine | KT_total | +0.363% | +0.215% to +0.363% | 9/9 |
| Ka 4-70 | Coarse | 10KQ | +2.667% | +2.449% to +2.667% | 9/9 |
| Ka 4-70 | Medium | 10KQ | +1.177% | +1.143% to +1.192% | 9/9 |
| Ka 4-70 | Fine | 10KQ | +0.937% | +0.843% to +0.943% | 9/9 |
| Ka 4-70 | Coarse | eta_BP | -2.909% | -2.968% to -2.909% | 9/9 |
| Ka 4-70 | Medium | eta_BP | -0.507% | -0.696% to -0.507% | 9/9 |
| Ka 4-70 | Fine | eta_BP | -0.388% | -0.515% to -0.388% | 9/9 |

- MARIN_KA470_19A · Coarse KT_nozzle crossed the 5% boundary between endpoints 1760 and 1920. Check a longer independent continuation before relying on the margin.

## P4119 · momentum diagnostics at J = 1.100

Final field at iteration 1,800. The reference comparison uses blade thrust only. The momentum check includes the blade and hub. Differences are integrated surface loads minus net outward convective transport, with positive axial force along +X and moment about −X.

| Grid | Blade (N) | Blade shortfall (N) | Hub (N) | Axial difference (N) | Angular difference (N m) |
|---|---:|---:|---:|---:|---:|
| Coarse | 23.8084 | 5.4841 | -1.9971 | +0.02471 | -2.60205 |
| Medium | 24.6013 | 4.6912 | -1.8361 | +0.04880 | -1.15289 |
| Fine | 24.8337 | 4.4588 | -2.0038 | +0.00864 | -0.20991 |

Partial steady control volume. Unresolved contributions include boundary diffusion, iteration residuals and discretization. The differences do not bound thrust or torque error.
The axial difference is small compared with the light-load thrust deficit. Investigate blade pressure distributions and include the unresolved terms before interpreting the torque difference.

Diagnostic archive docs/control-volume.json · SHA-256 `5967851bd9e02509918c49dc8ae7ecdfc0b511b209757e6231dc7fdb7b74a529`


## Traceability

See benchmarks/validation_summary.json for signed errors, sampling windows, checkpoint hashes, mesh identifiers and grid-index limitations.
- ka470/run-01 · iteration 400 · mesh `5511996bbadfcf662a33ac3cb796f1e80f6d6e0e42d3e02c650c59021a6ee299` · history `0fc9b0ad702335f4126a53b1325fec0a6a7e8bd1f7cb96b246cf118a41cd5c33`
- ka470/run-02 · iteration 1520 · mesh `5511996bbadfcf662a33ac3cb796f1e80f6d6e0e42d3e02c650c59021a6ee299` · history `d1b05ea7c2784d3f205d7bfab288378dfa42a5cc77a5df99fc934c10ce63b5d5`
- ka470/run-03 · iteration 760 · mesh `5511996bbadfcf662a33ac3cb796f1e80f6d6e0e42d3e02c650c59021a6ee299` · history `cb557f590b480a68cc99c8a28a07ac1e9d29beffe4613a08aafeb03c340c6032`
- ka470/run-04 · iteration 1160 · mesh `5511996bbadfcf662a33ac3cb796f1e80f6d6e0e42d3e02c650c59021a6ee299` · history `e0072066b2e4a766a693f8259f29e359a3ffcfc541693bd303450c13c35a757f`
- ka470/run-05 · iteration 960 · mesh `4ae00f565e89cd9b82fb4d6a7ff3c8f070718843512f7cc63aac61f5f646182d` · history `2b2c4aad0816585157e63de3384554e56bf4dda57ae621b27c14b86b111f47e5`
- ka470/run-06 · iteration 680 · mesh `4ae00f565e89cd9b82fb4d6a7ff3c8f070718843512f7cc63aac61f5f646182d` · history `dc3aea9cab987753dbdb9cd284c9e4f22c7fd8a37db6c3b248b02dadef5e1583`
- ka470/run-07 · iteration 960 · mesh `7cbcc85d2b0e31e686f47590f80575c055ea9c5c4072e3a3f18a43ad13924202` · history `dd98db3f3a18fdf26eff29f98d05ac871fe1083929b96dbbdb3e1cf2f2e99162`
- ka470/run-08 · iteration 960 · mesh `5f4591576778b963144123c7693d8edbbde9c1ba6dce7de0969722b8f96877b1` · history `e882770de86de2d8eb59cf9686c4a19347510e2b0456d8c8e924ca765b74c8af`
- ka470/run-09 · iteration 960 · mesh `50403e48fd741183b5fffd586ab0859420ece5bf4bfe90339a807c482e9b00b1` · history `a55c1993e2467b87410b5f534264e4b9480778a4ea135756a32b07b2d02c83ba`
- ka470/run-10 · iteration 960 · mesh `5a30920381f89685724a0af40c7fc220ef872f22ed2b7a58244052950c70628b` · history `dac8385196899730784bb3c2937f5c1d84a770896ce0efcdab832aa35beeb454`
- ka470/run-11 · iteration 960 · mesh `591f316f3b0a3417817e69c919a40a4c372a76f0b4837ede94fe566d2deeadb8` · history `3789dde88caa5c073ab2173e62edb82878a412d004cff5dff28be719c5eabf65`
- ka470/run-12 · iteration 1920 · mesh `5a30920381f89685724a0af40c7fc220ef872f22ed2b7a58244052950c70628b` · history `217393098d6863662fb3d3bb11314f904e646849e5cbf01299762b429cba0313`
- ka470/run-13 · iteration 1920 · mesh `591f316f3b0a3417817e69c919a40a4c372a76f0b4837ede94fe566d2deeadb8` · history `c748e4d851d60335bd1f9729b110ae031c78ea509b1937f9e9c7c781461bb734`
- ka470/run-14 · iteration 1920 · mesh `50403e48fd741183b5fffd586ab0859420ece5bf4bfe90339a807c482e9b00b1` · history `f9fa5a888d6e0ccddba9fc6ba0deb4ba72a9ac7340484f4d38fdf5c9b8de1934`
- ka470/run-15 · iteration 2880 · mesh `5a30920381f89685724a0af40c7fc220ef872f22ed2b7a58244052950c70628b` · history `13215325fefb37067a4ee8f9fa2e03a17dc3fd514906c9993463e4d7698c50fe`
- ka470/run-16 · iteration 2880 · mesh `591f316f3b0a3417817e69c919a40a4c372a76f0b4837ede94fe566d2deeadb8` · history `0470ca58c08d01baf914caa5c763c1806d60d97d4056bf1be413a5f7da7ffb63`
- ka470/run-17 · iteration 2880 · mesh `50403e48fd741183b5fffd586ab0859420ece5bf4bfe90339a807c482e9b00b1` · history `92b982dafba4d9b400a27e8a3861984125aeb81ef40caeb9f99b5e212d42cae3`
- ka470/run-18 · iteration 960 · mesh `86cc1cac8b82b6c435b6b3577be76e0bb74575b0659d7f5d9374629b7ce6c5d3` · history `751dbb13953e1038ee4a0d4a2b81288627b7af5e306a6e5cf6509dac6ac42836`
- ka470/run-19 · iteration 1920 · mesh `86cc1cac8b82b6c435b6b3577be76e0bb74575b0659d7f5d9374629b7ce6c5d3` · history `2151e91aa1b785d608415e6505f54e1644547155158fe63aa20567f8258b4641`
- ka470/run-20 · iteration 2880 · mesh `86cc1cac8b82b6c435b6b3577be76e0bb74575b0659d7f5d9374629b7ce6c5d3` · history `8da5d15ad96e6f792f160807b7b4ce93a9e11e005ca21fffb5594fe14de46055`
- p4119/run-01 · iteration 780 · mesh `3e0dc11ba9364d6dfb6170ff72752ae2c79daf1097bc3f3a71966d128aee21ba` · history `309e20b7c7d4d99b50db78338f27f463db16411456a0049a9150bbe3341e5df2`
- p4119/run-02 · iteration 900 · mesh `929323226def7dfe673f77b01bf612e994d02282fd282f9b2d75ed739a6a258d` · history `0c467ec459d153bc841c3bb84b027001e47bea319c2d77168c2bb658bdf02b21`
- p4119/run-03 · iteration 360 · mesh `52ef2d0d4765d57859f38682604e7e2fae104de927cf3b700fc85d23a6f8933b` · history `0cc812fef73452315c69de8223a09fdcc129efa58b9d38f0876c84088e7ec9b6`
- p4119/run-04 · iteration 360 · mesh `0b25f1116370cbfd49985efe22de56e9f574f318946f738acdbeed6d8e2e3429` · history `6ccc31288f1230faed76d1bf9f507a9a92bcf79c73a981b01970a86af2788baf`
- p4119/run-05 · iteration 360 · mesh `b3f60b8a921f3c279ee7934d40e82d1e45f6a20540644fb0da66cd4f3f9dde37` · history `d1f25d7862271e2df6f04124ae5363399a83263b51bf15ee70f7155180bf62b2`
- p4119/run-06 · iteration 720 · mesh `cb0c1e6f174ffca819934befd9fe7447ed559dc323c1af5e736ad3f1f93ddb7f` · history `5eeccba5adfaf8d8305c23a429fd666dd9ffe872284acd41bd15c789a2a083f0`
- p4119/run-07 · iteration 720 · mesh `2ae1e3acc561eef30969eb6e7e2386be6c60cb41787187f77bcdd297d3bf9e35` · history `cdebff9a5d97277c1484ab729ea4d1583034b525fe20ef9570efa511520a0490`
- p4119/run-08 · iteration 440 · mesh `1a6787b8fe9463f3d62c05355b23fb58b78b3731a2b378e0d2c98e67e552ace2` · history `da8ffdc8e4faa6dd7f397e39c545abcc2c1f80677c28e5184321d1f2e0d63e16`
- p4119/run-09 · iteration 1800 · mesh `cb0c1e6f174ffca819934befd9fe7447ed559dc323c1af5e736ad3f1f93ddb7f` · history `a19c5a936d123f61fe5fbba92dcd2911b97a6f16bc1c7c47e15d0ea4d3febbca`
- p4119/run-10 · iteration 1800 · mesh `2ae1e3acc561eef30969eb6e7e2386be6c60cb41787187f77bcdd297d3bf9e35` · history `f57e15be14b8862a05e651f90566dd7c2eeeb0623b200cda7eb628fab395e287`
- p4119/run-11 · iteration 1800 · mesh `1a6787b8fe9463f3d62c05355b23fb58b78b3731a2b378e0d2c98e67e552ace2` · history `6ff7254fd842fb3530b8753f50b0df24308d44418c0541b1c7ff2b6e228825cb`
- p4119/run-12 · iteration 720 · mesh `30bf8967aefad8d493ace6fbba7bf917c1a4d3237c0be0d62cf2532dc95b173c` · history `8c588a7299cd641910a22ab35387d13c3185659530098c2e905cfed512f5bc56`
- p4119/run-13 · iteration 720 · mesh `b3cb7b1ec6d4ddf79da14d6ec3a75ff061ba70d6e726d354fa7ff744abbdc542` · history `cc9cc83cc390e350e1ce87e0c8cafbc3811e108ed30d1dd646026a6b5a38d2b8`
- p4119/run-14 · iteration 440 · mesh `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` · history `e789fe02439457d2e0fb3c558b07c7a58b8b333217f6304dac0e620d0ddc2ef8`
- p4119/run-15 · iteration 1800 · mesh `30bf8967aefad8d493ace6fbba7bf917c1a4d3237c0be0d62cf2532dc95b173c` · history `7b6f5b2a365e179f027ef7d57de2016517c05199c68557bdaf367d84e1e04648`
- p4119/run-16 · iteration 1800 · mesh `b3cb7b1ec6d4ddf79da14d6ec3a75ff061ba70d6e726d354fa7ff744abbdc542` · history `be91a87d30a9e94d2715b763db8caddc1b4ce8e6a94d511e2d351876d8914c68`
- p4119/run-17 · iteration 1800 · mesh `9d22b4e3b2835f9fb45e16203e4c0af7186503d36799f0b100d1662d490a3ed9` · history `ba6ac41a241cdbdd55b2f0bf34a185d8f29c01dd4c0fecb67b96553ef24b979d`
- p4119/run-18 · iteration 720 · mesh `69bba9d5165903252de8039dc083a6194567a982bf01e73ea49cf3c4657cf880` · history `1685a871dfc5042350f201c5d4b340128a9490ab2b9719b2ddbf742517f5c147`
- p4119/run-19 · iteration 720 · mesh `76164d12d045a53b94c999f9d849df8ee938279ed6d2192b09914590a134a2c0` · history `c5a47df45ee900a28bf97246269746bd75621c0ba5ca4c4880934a43cd35dd1b`
- p4119/run-20 · iteration 720 · mesh `e9a25e391ca549e80ebe166625258d6bbb1852ede69762ab8609eae02b01fcb9` · history `45b4467aa37377f54c48238538b3beee6e26133ae3b1a1394765646e04026a47`
- p4119/run-21 · iteration 1800 · mesh `69bba9d5165903252de8039dc083a6194567a982bf01e73ea49cf3c4657cf880` · history `86092e6ade6a9fded642ba01410cedbc87826025fb5d6f1dc72410e90eb11a4e`
- p4119/run-22 · iteration 1800 · mesh `76164d12d045a53b94c999f9d849df8ee938279ed6d2192b09914590a134a2c0` · history `2a2a4ea2fe59124cd9e3159d8d48419d49f2276376b2b6b98c037947c41bda8b`
- p4119/run-23 · iteration 1800 · mesh `e9a25e391ca549e80ebe166625258d6bbb1852ede69762ab8609eae02b01fcb9` · history `af24be6c89de9648ee1a46d14c33e1aa7d83ebdd64748a73b6afa6ed41dbe229`
- device-261.json · SHA-256 `9d6dc35c70e34fd6dd82e2399485e8fb0c2024a8c5f442c258e9dc25a77b4254`
- validation_summary.json · SHA-256 `656301a19cbf464831058adbe744c65d8c04216a1ca1aaa9fcef7180cdc99269`
- validation_report.pdf · SHA-256 `561aee73e663bcceec623a1c60089b48ff2f27912ffd9d661344d41c5a46c46d`
