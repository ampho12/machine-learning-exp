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
          pip
          setuptools
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [
            pythonEnv
            pkgs.git
          ];

          shellHook = ''
            export VENV_DIR="$PWD/.venv"

            if [ ! -d "$VENV_DIR" ]; then
              echo "Creating venv with system-site-packages..."
              python -m venv "$VENV_DIR" --system-site-packages
              source "$VENV_DIR/bin/activate"
              pip install segment-anything --no-deps
            else
              source "$VENV_DIR/bin/activate"
            fi

            echo "Python: $(python --version)"
            echo "Torch:  $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'not found')"
            echo "SAM:    $(python -c 'import segment_anything; print("ok")' 2>/dev/null || echo 'not found')"
          '';
        };
      }
    );
}
