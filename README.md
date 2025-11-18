## prpseg-pas-setup

Turn-key environment + dataset prep utilities for running **PrPSeg / HATs** training with the public PAS-GTuft renal pathology subset.

### Repository contents
- `HATs/` – official HATs repo with:
  - environment spec `environment_prpseg.yml`
  - PAS-GTuft helper script `scripts/prepare_pas_gtuft_csv.py`
  - updated training/testing entries pointing at the generated CSVs by default
  - `data/pas_gtuft/train|val/data_list.csv` referencing the tuft masks bundled by the dataset authors

### Prerequisites
1. Windows or Linux box with Git, Conda (Miniconda/Anaconda), and a CUDA-capable GPU (compute ≥ 7.0 recommended).
2. NVIDIA drivers + CUDA runtime matching the desired PyTorch wheels (12.1 in the commands below).
3. PAS-GTuft dataset download from the authors (keep the original folder layout; you only need one folder to get started).

### Quick start
```bash
git clone https://github.com/muteekhan06/prpseg-pas-setup.git
cd prpseg-pas-setup/HATs
```

1. **Create/activate the Conda env**
   ```bash
   conda env create -f environment_prpseg.yml
   conda activate prpseg
   ```
2. **Install CUDA-enabled PyTorch wheels**
   (skip on CPU-only hosts; training script will refuse to start without CUDA)
   ```bash
   pip install --upgrade --force-reinstall \
     torch==2.4.1+cu121 torchvision==0.19.1+cu121 torchaudio==2.4.1+cu121 \
     --extra-index-url https://download.pytorch.org/whl/cu121
   ```
3. **Place the PAS-GTuft PNG/mask pairs somewhere on disk** and generate CSVs pointing to them:
   ```bash
   python scripts/prepare_pas_gtuft_csv.py \
     --images-dir "C:\path\to\pas-gtuft-data" \
     --output-root data\pas_gtuft
   ```
   - Use `--layer-id`, `--task-id`, `--mask-filter` to adapt the metadata if you point to other targets (defaults: layer 1 / task 3 i.e., tuft).
4. **Run a sanity check** (CPU-friendly) to make sure dataloaders can see your PNGs:
   ```bash
   python -c "from MOTSDataset_2D_Patch_supervise_csv_512 import MOTSDataSet; \
     from torch.utils.data import DataLoader; \
     ds = MOTSDataSet('data/pas_gtuft/train/data_list.csv','',max_iters=4,crop_size=(512,512)); \
     print(len(ds))"
   ```

### Training
```bash
python train_EfficientSAM_HATs.py ^
  --trainset_dir data\pas_gtuft\train\data_list.csv ^
  --valset_dir data\pas_gtuft\val\data_list.csv ^
  --batch_size 1 ^
  --num_epochs 100 ^
  --itrs_each_epoch 250 ^
  --reload_from_checkpoint False
```
Key notes:
- Uses EfficientSAM backbone by default; uncomment the PrPSeg UNet in `train_EfficientSAM_HATs.py` if you prefer CNN-only.
- Training enforces CUDA availability; run this on a GPU node.
- Change `--snapshot_dir` to a writable path with enough space for checkpoints.

### Testing / inference
```bash
python Testing_EfficientSAM.py \
  --valset_dir data/pas_gtuft/val/data_list.csv \
  --reload_path path\to\checkpoint.pth \
  --FP16 False
```

### Troubleshooting
- **Slow dependency installs** – rerun the `pip install ...cu121` command; the README contains the exact line.
- **`np.sctypes` error** – ensure the environment uses NumPy 1.26.x (locked in `environment_prpseg.yml`).
- **Apex missing** – FP16 defaults to off if Apex is not available; turn it on only after installing NVIDIA Apex.
- **CPU-only testing** – dataloaders/tests work, but actual training requires CUDA and will exit early otherwise.
