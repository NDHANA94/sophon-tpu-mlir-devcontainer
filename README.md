## VSCODE Devcontainer for exporting `bmodel` from `onnx` models

This `devcontainer` is already configured for `TPU-MLIR` with all necessary dependencies to help you easily export `bmodel` files from `onnx` models.

### Setup

1. Pull the docker image: 
    ```bash
    docker pull sophgo/tpuc_dev:v3.4
    ```
    - If the pulling fails, you can download the required image file from the official website development materials [here](https://developer.sophgo.com/site/index/material/86/all.html)

2. Open this folder in VSCode as remote container:
    - Install the "Remote - Containers" extension in VSCode if you haven't already.
    - Open the command palette (Ctrl+Shift+P) and select "Remote-Containers: Open Folder in Container..."
    - Choose this folder to open it in the devcontainer.



### Usage

- Once the `devcontainer` is set up and running, you can use the provided `export_bmodel.py` script and `config.yaml` in `/workspace/model_transformer` directory to convert your `onnx` model to `bmodel`.


### References: 
- [TPU-MLIR GitHub Repository](https://github.com/sophgo/TPU-MLIR)
- [TPU-MLIR Wiki](https://tpumlir.org/quick_start_en/index.html)
- [Sophgo Developer Website](https://developer.sophgo.com/site/index/material/86/all.html)



### Developer Information
> - Maintainer: W.M. Nipun Dhananjaya
> - Email: nipun.dhananjaya@gmail.com