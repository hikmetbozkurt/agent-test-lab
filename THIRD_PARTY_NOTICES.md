# Third-party notices

The [MIT license](LICENSE) applies to the original project code and documentation. Third-party assets, data, and dependencies retain their own terms.

| Material | Source and terms |
| --- | --- |
| Base anatomy used in the agent sculptures | Blender Studio and community contributors. The selected human base-mesh collection credits Dan Ulrich and is distributed under CC0. The GLBs in `web/public/assets/` are project adaptations. [Blender Studio asset bundle](https://www.blender.org/download/demo-files/) |
| Shared brain anatomy | Innerscene. The source GLB in `assets/source/brain/` identifies CC0 1.0 in its embedded metadata. The browser GLB is a processed asset derived from that source. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| UCI Human Activity Recognition Using Smartphones | Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge Luis Reyes-Ortiz. The source dataset is licensed under CC BY 4.0. This project ships a small derived replay and summary results. See the [data preparation code](research/data.py) and [evaluation configuration](research/configs/har.json). [UCI dataset and citation](https://doi.org/10.24432/C54S4K) |
| Interface design reference | Unslop by Damir Sokolovsky informed earlier interface refinements. [Unslop](https://github.com/heydamir/unslop) |

Dependencies are listed in [the browser lockfile](web/package-lock.json) and [the research requirements](research/requirements.txt). Their project notices apply.
