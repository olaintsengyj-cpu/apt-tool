#!/bin/bash
m=$1; t=$2; f=$3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
/tmp/venv/bin/python -I /home/user/apt-tool/examples/radius_meaning.py /tmp/work/scan2/${m}_${t}_F${f} new $m $t $f 30 > /tmp/work/scan2/${m}_${t}_F${f}.log 2>&1
