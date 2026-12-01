WORKSPACE_DIR=$HOME/.holosoma_deps
# An explicit root takes priority; otherwise reuse an existing installation.
if [ -n "${HOLOSOMA_CONDA_ROOT:-}" ]; then
  CONDA_ROOT=$HOLOSOMA_CONDA_ROOT
elif [ -f "$WORKSPACE_DIR/miniconda3/bin/activate" ]; then
  CONDA_ROOT=$WORKSPACE_DIR/miniconda3
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
  CONDA_ROOT=$HOME/miniconda3
else
  # Installers use this location when Miniconda is not installed yet.
  CONDA_ROOT=$WORKSPACE_DIR/miniconda3
fi
