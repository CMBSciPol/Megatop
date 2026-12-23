#!/bin/bash
ulimit -c 0        # pas de core dumps
module purge
module load arch/h100        # décommenter pour tourner sur H100
module load uv
module load openmpi/4.1.8 gcc/12.2.0 fftw/3.3.10 gsl/2.7.1
module load uv cuda/12.8.0

# --- Environnement Python ---
UV_ENV=/lustre/fsn1/projects/rech/rzt/und55eg/venvs/uv_env
source "$UV_ENV/bin/activate"
export PYTHONPATH=$SCRATCH/mpi4py_h100:$PYTHONPATH

# --- Bibliothèques : CUDA de JAX en priorité, puis cfitsio ---
#NVIDIA_LIBS=$(printf '%s:' "$UV_ENV"/lib/python3.12/site-packages/nvidia/*/lib)
#export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH}"
export LD_LIBRARY_PATH=/lustre/fshomisc/sup/hpe/spack_soft/cfitsio/4.2.0/intel-19.1.3-crrnym5zc4qxfktsf3lslkkemek75nsq/lib:$LD_LIBRARY_PATH

# --- Réglages MPI / JAX ---
export FI_PROVIDER=tcp
export SLURM_MPI_TYPE=pmix
export PSM2_CUDA=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
#export TF_GPU_ALLOCATOR=cuda_malloc_async
export PYTHONUNBUFFERED=1
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pmix=^s1,s2
#export EQX_ON_ERROR=nan
export JAX_ENABLE_X64=1
export PYTHONFAULTHANDLER=1
export JAX_PLATFORMS=cpu
export DUCC0_NUM_THREADS=$SLURM_CPUS_PER_TASK

# --- Environnement Python ---
#UV_ENV=/lustre/fsn1/projects/rech/rzt/und55eg/venvs/uv_env
#source "$UV_ENV/bin/activate"

# --- Bibliothèques CUDA de JAX en priorité ---
#NVIDIA_LIBS=$(printf '%s:' "$UV_ENV"/lib/python3.12/site-packages/nvidia/*/lib)
#export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH}"
#export LD_LIBRARY_PATH=/lustre/fshomisc/sup/hpe/spack_soft/cfitsio/4.2.0/intel-19.1.3-crrnym5zc4qxfktsf3lslkkemek75nsq/lib:$LD_LIBRARY_PATH

# --- Réglages MPI / JAX ---
#export FI_PROVIDER=tcp
#export SLURM_MPI_TYPE=pmix
#export PSM2_CUDA=0
#export XLA_PYTHON_CLIENT_PREALLOCATE=false
#export PYTHONUNBUFFERED=1

PARAM_FILE="../paramfiles/default_config.yaml"

#echo 'export SO_NOMINAL_HITMAP_PATH=/tmp/so_nominal_hitmap.fits' >> ~/.zshrc
export SO_NOMINAL_HITMAP_PATH=$WORK/data/so_nominal_hitmap.fits
export MEGATOP_PLANCK_GALMASK=/lustre/fswork/projects/rech/rzt/und55eg/Project/UV/ProtoMegatop/data/HFI_Mask_GalPlane-apo0_2048_R2.00.fits

echo "Running pipeline with paramfile: ${PARAM_FILE}"
echo "Babinks 2?"

#conda init bash
#source ~/.bashrc
#conda activate megatop


echo "------------------------------------------------------------"
echo "|                        MASK-HANDLER                      |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-mask-run) --config ${PARAM_FILE}
#megatop-mask-run --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting mask outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-mask-plot) --config ${PARAM_FILE}
#megatop-mask-plot --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                       BINNING-MAKER                      |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-binning-run) --config ${PARAM_FILE}
echo ""
echo ""

echo "------------------------------------------------------------"
echo "|                           MOCKER                         |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-mock-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting mocker outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-mock-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|            TRANSFER FUNCTION COMPUTATION                  |"
echo "------------------------------------------------------------"
#megatop-TFcomputing-run --config ${PARAM_FILE}
echo ""
echo ""

echo "------------------------------------------------------------"
echo "|                       PRE-PROCESSER                      |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-preproc-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting pre-processer outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-preproc-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                  NOISE PREPROCESSING                     |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noise-preproc-run) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                NOISE-COVARIANCE COMPUTATION              |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noisecov-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting noise covariance outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noisecov-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                    COMPONENT SEPARATION                  |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-compsep-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting component separater outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-compsep-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                     SPECTRA ESTIMATION                   |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-map2cl-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting spectra estimater outputs"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-map2cl-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|                  NOISE SPECTRA ESTIMATION                |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noisespectra-run) --config ${PARAM_FILE} --n_noise 25 --start_noise 25
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noisespectra-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting noise spectra estimater outputs"
env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-noisespectra-plot) --config ${PARAM_FILE}

echo "------------------------------------------------------------"
echo "|            COSMOLOGICAL PARAMETERS ESTIMATION            |"
echo "------------------------------------------------------------"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-cl2r-run) --config ${PARAM_FILE}
echo ""
echo ""
echo "Plotting r statistics"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-cl2r-plot) --config ${PARAM_FILE}
echo ""
echo "Plotting mcmc results statistics"
#env LD_PRELOAD=/usr/lib64/slurm/libslurmfull.so srun --overlap --mem=35000M -n 1 python $(which megatop-cl2r_mcmc-plot) --config ${PARAM_FILE}