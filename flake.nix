{
  description = "Python development environment with SAM";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };
  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        pythonEnv = pkgs.python3.withPackages (ps: with ps; [
          torch-bin
          torchvision-bin
          opencv4
          numpy
          scipy
          trimesh
          h5py
          scikit-learn
          imageio
          pillow
          pip
          setuptools
          yourdfpy
          webdataset
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [
            pythonEnv
            pkgs.git
            pkgs.cudaPackages.cudatoolkit
          ];

          shellHook = ''
            export VENV_DIR="$PWD/.venv"

            if [ ! -d "$VENV_DIR" ]; then
              echo "Creating venv with system-site-packages..."
              python -m venv "$VENV_DIR" --system-site-packages
              source "$VENV_DIR/bin/activate"
              pip install segment-anything --no-deps
              pip install huggingface_hub
            else
              source "$VENV_DIR/bin/activate"
            fi

            # Clone and install SAM 3 if not already present
            SAM3_DIR="$PWD/.sam3"
            if [ ! -d "$SAM3_DIR" ]; then
              echo "Cloning SAM 3..."
              git clone https://github.com/facebookresearch/sam3.git "$SAM3_DIR"
              pip install einops timm ftfy regex iopath pycocotools
              pip install -e "$SAM3_DIR[notebooks]"
            fi

            # # Make GraspGen importable via PYTHONPATH (no CUDA compilation needed)
            # if [ -d "$PWD/GraspGen" ]; then
            #   export PYTHONPATH="$PWD/GraspGen:$PYTHONPATH"
            #   if ! python -c "import omegaconf" 2>/dev/null; then
            #     echo "Installing GraspGen runtime deps..."
            #     pip install omegaconf hydra-core addict tensordict meshcat "diffusers==0.11.1" timm pyzmq msgpack msgpack-numpy
            #   fi
            # else
            #   echo "GraspGen: not found (clone GraspGen repo to \$PWD/GraspGen first)"
            # fi

            echo "Python:    $(python --version)"
            # echo "Torch:     $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'not found')"
            # echo "SAM:       $(python -c 'import segment_anything; print("ok")' 2>/dev/null || echo 'not found')"
#             echo "GraspGen:  $(python -c '
# import sys
# from unittest.mock import MagicMock
# for m in ["spconv","spconv.pytorch","torch_scatter","webdataset"]:
#     sys.modules[m]=MagicMock()
# from grasp_gen.grasp_server import GraspGenSampler
# print("ok")
# ' 2>/dev/null || echo 'not found')"
          '';
        };
      }
    );
}
