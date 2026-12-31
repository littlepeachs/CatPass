# Third-party materials

## DPA4-Beta

[DeepModeling Community, DPA4-Beta](https://huggingface.co/deepmodelingcommunity/DPA4-Beta/tree/e3434102da523053344fb2d604ce0122a983b6ce) is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [model repository](https://huggingface.co/littlepeachs/CatPass) hosts the original multi-task checkpoint unchanged as `weights/DPA4-Beta.pt`. Inference selects the OC20M head. The noncommercial restriction applies to this potential. Retain attribution and the license link with redistributed copies and indicate modifications.

- Revision `e3434102da523053344fb2d604ce0122a983b6ce`

## MolGEN

The equivariant transformer layers adapt [tuoping/MolGEN](https://github.com/tuoping/MolGEN/tree/e6f675b) at revision `e6f675b`. The [MIT notice](licenses/MolGEN-LICENSE) applies to the upstream code. Changes include native PyTorch scatter operations, periodic pair geometry, endpoint conditioning, fixed slab constraints and the inference wrapper. The MolGEN-PBC weights on Hugging Face belong to this periodic adaptation.

## OC20NEB

The Open Catalyst Project supplies the [OC20NEB benchmark](https://fair-chem.github.io/catalysts/datasets/oc20neb.html). See [CatTSunami](https://arxiv.org/abs/2405.02078) for the dataset and evaluation context. The original trajectory archive is available from the project. Follow its applicable terms when obtaining and using the dataset.

These notices concern their respective third-party materials. They do not grant a license to other components.
