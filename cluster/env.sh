# Entorno del proyecto en el CESGA. Todo vive dentro de $STORE/HeadlandRL;
# no se toca el .bashrc de la cuenta. Uso: source cluster/env.sh
export PROJ=$STORE/HeadlandRL
export PATH=$PROJ/.tools/bin:$PATH
export UV_CACHE_DIR=$PROJ/.tools/uv-cache
export UV_PYTHON_INSTALL_DIR=$PROJ/.tools/uv-python
