# CS 643 Programming Assignment 2: Energy Consumption Prediction (Spark MLlib on AWS)

Parallel model training on a 4-node EMR Spark cluster, a prediction app on a single EC2 instance, and a Docker image of the prediction app.

- **GitHub:** https://github.com/PavanRahul7/CS643-PA2-Spark-MLlib-energy-prediction
- **Docker Hub:** https://hub.docker.com/r/pavanrahul2/cs643-energy-predict
- **Validation RMSE:** **0.0137** (GeneralizedLinearRegression)

Quick run for graders:

```bash
sudo docker run --rm -v /folder/with/testfile:/data \
  pavanrahul2/cs643-energy-predict:latest /data/TestDataset.csv
```

## Files

| File | Purpose |
|---|---|
| `train.py` | Parallel training on the Spark cluster. Tries 4 MLlib algorithms with small parameter grids, scores each on the validation set, and saves the best `PipelineModel`. |
| `predict.py` | Prediction app. Loads the saved model, reads the test CSV given on the command line (default `/data/TestDataset.csv`) and prints the RMSE. |
| `pipeline_utils.py` | Shared CSV loading (header cleanup, `,` or `;` separator detection, type casting) and feature pipeline (StringIndexer, OneHotEncoder, VectorAssembler). |
| `Dockerfile`, `requirements.txt` | Prediction container: Python 3.10 (Debian bookworm), OpenJDK 17, PySpark 3.5.1, numpy and the trained model. |
| `model/` | The trained Spark `PipelineModel`, built into the Docker image. |
| `screenshots/` | Screenshots of each step on AWS. |

## Algorithms and results

All four models are lightweight: 800 training rows, shallow trees (GBT depth 3), small forests and closed-form or IRLS linear solvers. The whole training run takes about 1 to 2 minutes.

| Algorithm | Why it was tried | Best validation RMSE |
|---|---|---|
| GeneralizedLinearRegression (Gaussian, identity link, IRLS solver) | Linear model fitted by iteratively reweighted least squares; also gives coefficient standard errors and p-values | **0.0137 (selected)** |
| LinearRegression (ElasticNet grid) | Baseline the assignment asks to start with | 0.0137 |
| GBTRegressor (depth 3, up to 100 iterations) | Boosted trees, captures non-linear effects | 92.6 |
| RandomForestRegressor (30 to 60 trees, depth 10) | Bagged trees, low variance | 202.6 |

**Finding: why the linear models win.** The energy target in this dataset is an exact linear formula of the features: about 2050 + 0.05 x sqft + 10 x occupants + 20 x appliances - 5 x temperature, plus 500 for Industrial, -500 for Residential and -50 on weekends. The 0.0137 RMSE comes only from the 2-decimal rounding in the CSV. Tree models approximate a straight line with steps, so they do far worse. `train.py` still runs all four for comparison and picks the winner automatically. FMRegressor (factorization machines) was also tried and dropped, because it could not fit the un-centred target in a reasonable number of iterations (RMSE 675+).

---

## Step-by-step setup and execution

These steps use an AWS Academy Learner Lab in `us-east-1`, the key pair `cs643-pa2.pem` and the S3 bucket `energy-data-pavan`.

### Step 1. Create an S3 bucket and upload the data and code

In the AWS console, go to **S3 > Create bucket**, name it `energy-data-pavan` and keep the defaults. S3 bucket names allow only lowercase letters, digits, hyphens and dots, and must be unique across all of AWS. Upload these files to the top level of the bucket:

- `TrainingDataset.csv`
- `ValidationDataset.csv`
- `train.py`
- `pipeline_utils.py`

Resulting bucket layout:

```
s3://energy-data-pavan/TrainingDataset.csv
s3://energy-data-pavan/ValidationDataset.csv
s3://energy-data-pavan/train.py
s3://energy-data-pavan/pipeline_utils.py
```

### Step 2. Create a key pair

Go to **EC2 > Key pairs > Create key pair**, name it `cs643-pa2`, choose type RSA and format `.pem`, and download it.

On Windows, lock the key down so SSH accepts it (PowerShell):

```powershell
icacls .\cs643-pa2.pem /inheritance:r
icacls .\cs643-pa2.pem /grant:r "$($env:USERNAME):(R)"
```

On macOS or Linux: `chmod 400 cs643-pa2.pem`

### Step 3. Create the 4-node EMR Spark cluster

Go to **EMR > Clusters > Create cluster**:

1. **Name:** `My cluster`
2. **Release:** `emr-7.14.0` (Spark 3.5.8, Hadoop 3.4.2)
3. **Application bundle:** Spark
4. **Cluster configuration:** Uniform instance groups
   - Primary: 1 x `m5.xlarge`
   - Core: 3 x `m5.xlarge`
   - Task: 0 (removed)
   - Total: **4 EC2 instances**
5. **Networking:** default VPC and subnet
6. **EC2 key pair:** `cs643-pa2`
7. **IAM roles:** service role `EMR_DefaultRole`, instance profile `EMR_EC2_DefaultRole`
8. Click **Create cluster** and wait until the status is **Waiting** (about 8 to 12 minutes).

![EMR cluster summary: 1 primary and 3 core nodes, status Waiting](<img width="1911" height="1012" alt="Screenshot 2026-12-09 152039" src="https://github.com/user-attachments/assets/deedd170-c4fe-493b-9618-468aecb0294e" />
)

The 4 cluster nodes run as `m5.xlarge` EC2 instances:

![EC2 console showing the 4 running m5.xlarge EMR nodes](<img width="1917" height="1013" alt="Screenshot 2026-12-09 152010" src="https://github.com/user-attachments/assets/9a6b6b14-f30f-4ff6-8bf6-9528c568f61a" />
)

Then open SSH. On the cluster page, under **EC2 security groups**, click the **Primary node** security group. Choose **Edit inbound rules > Add rule**, set Type **SSH**, Port **22**, Source **My IP**, and save.

Note: the console's "Connect to the Primary node using SSM" link shows an error ("Sessions are not enabled on cluster"). That feature isn't needed; use regular SSH.

### Step 4. Run parallel training on the cluster

Connect to the primary node. The user name is `hadoop`:

```bash
ssh -i cs643-pa2.pem hadoop@<Primary node public DNS>
```

On the primary node, get the code (either from GitHub or from S3):

```bash
sudo yum install -y git
git clone https://github.com/PavanRahul7/CS643-PA2-Spark-MLlib-energy-prediction.git
cd CS643-PA2-Spark-MLlib-energy-prediction
# or: aws s3 cp s3://energy-data-pavan/train.py . && aws s3 cp s3://energy-data-pavan/pipeline_utils.py .
```

Run the training on YARN across the cluster:

```bash
spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 3 \
  --executor-cores 2 \
  --executor-memory 2g \
  --py-files pipeline_utils.py \
  train.py \
  s3://energy-data-pavan/TrainingDataset.csv \
  s3://energy-data-pavan/ValidationDataset.csv \
  s3://energy-data-pavan/model
```

The job runs as a YARN application (`Spark master: yarn`) with executors on the core nodes. It ends with:

```
===== Best model per algorithm (validation RMSE) =====
GeneralizedLinearRegression  RMSE=    0.0137 ...
LinearRegression             RMSE=    0.0137 ...
GBTRegressor                 RMSE=   92.6369 ...
RandomForestRegressor        RMSE=  202.5637 ...

Selected model: GeneralizedLinearRegression {'regParam': 0.0}  validation RMSE = 0.0137
Model saved to s3://energy-data-pavan/model
```

To see the parallel executors, open the cluster page and go to **Spark History Server**, select the application, then open the **Executors** tab. Executors are listed on several different hosts.

Check that the model was written:

```bash
aws s3 ls s3://energy-data-pavan/model/ --recursive
```

Then **terminate the cluster** in the EMR console (select the cluster, then **Terminate**), because EMR bills while it runs.

### Step 5. Prediction on a single EC2 instance (without Docker)

Go to **EC2 > Launch instance**:

- **AMI:** Ubuntu Server 24.04 LTS
- **Instance type:** `t2.medium` (2 vCPU, 4 GB RAM; `t2.micro` is too small for Spark)
- **Key pair:** `cs643-pa2`
- **Storage:** **20 GB** (the default 8 GB runs out of space during the Docker build)
- **Network settings:** auto-assign public IP enabled; security group allows SSH (22)
- **Advanced details > IAM instance profile:** `LabInstanceProfile` / `LabRole`, so the instance can read the S3 bucket

Connect and set up:

```bash
ssh -i cs643-pa2.pem ubuntu@<EC2 public DNS>

sudo apt-get update
sudo apt-get install -y openjdk-17-jre-headless python3-venv python3-pip git unzip
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip
unzip -q awscliv2.zip && sudo ./aws/install

git clone https://github.com/PavanRahul7/CS643-PA2-Spark-MLlib-energy-prediction.git
cd CS643-PA2-Spark-MLlib-energy-prediction

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Model trained on the cluster
rm -rf model
aws s3 cp s3://energy-data-pavan/model ./model --recursive

# Test file (the validation file is used for testing)
aws s3 cp s3://energy-data-pavan/ValidationDataset.csv .

python predict.py ValidationDataset.csv
```

Output:

```
Model: GeneralizedLinearRegressionModel
Rows evaluated: 200
RMSE: 0.0137
```

The grader runs it the same way with their file: `python predict.py /path/to/TestDataset.csv`. An optional second argument points to a different model folder.

### Step 6. Build the Docker image and push to Docker Hub

On the same EC2 instance, inside the repo folder (with the cluster model in `./model`):

```bash
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker ubuntu
newgrp docker            # apply the docker group in this session

docker build -t pavanrahul2/cs643-energy-predict:latest .
```

![Docker image built successfully on EC2](<img width="1245" height="578" alt="image" src="https://github.com/user-attachments/assets/2adbc674-848c-42ee-a382-756eab2c45c6" />

<img width="1252" height="691" alt="image" src="https://github.com/user-attachments/assets/e253075a-78e9-45ef-9a89-e06e169b4f9f" />
)

Push it to Docker Hub. Log in with a Docker Hub personal access token as the password:

```bash
docker login -u pavanrahul2
docker push pavanrahul2/cs643-energy-predict:latest
```

Docker Hub: https://hub.docker.com/r/pavanrahul2/cs643-energy-predict

### Step 7. Run the prediction with Docker

The test file stays on the host and is mounted into the container with `-v`:

```bash
mkdir -p ~/testdata
cp ValidationDataset.csv ~/testdata/

docker run --rm -v ~/testdata:/data \
  pavanrahul2/cs643-energy-predict:latest /data/ValidationDataset.csv
```

![Prediction with Docker on EC2: RMSE 0.0137](<img width="1222" height="213" alt="image" src="https://github.com/user-attachments/assets/40cb5446-8980-4253-8a2d-b62a31add9c3" />
)

The image includes the trained model and all dependencies, so on any machine with Docker either style works:

```bash
# Style 1: mount a folder and pass the file path as the argument
sudo docker run --rm -v /folder/with/testfile:/data \
  pavanrahul2/cs643-energy-predict:latest /data/TestDataset.csv

# Style 2: mount the file itself at /data/TestDataset.csv, no argument needed
sudo docker run --rm -v /full/path/TestDataset.csv:/data/TestDataset.csv \
  pavanrahul2/cs643-energy-predict:latest
```

On Windows with Docker Desktop (PowerShell):

```powershell
docker run --rm -v C:\path\to\folder:/data pavanrahul2/cs643-energy-predict:latest /data/TestDataset.csv
```

The app accepts comma or semicolon separated files, with or without quoted headers.

### Step 8. Clean up

Terminate the EMR cluster and stop or terminate the prediction EC2 instance. Keep the S3 bucket until grading is done.

---

## Issues found while running on AWS, and fixes

| Issue | Cause | Fix |
|---|---|---|
| SSH `Permission denied (publickey)` | The `.pem` file was not at the path given to `ssh -i` | Pointed `-i` at the actual key file and restricted its permissions |
| SSH `Connection timed out` | The security group had no SSH rule for the current IP (mobile hotspot IP changes) | Added an inbound SSH rule on the instance's own security group (`launch-wizard-2`) |
| `PATH_NOT_FOUND ... data/TrainingDataset.csv` | The CSVs were at the top level of the bucket, not in `data/` | Used `s3://energy-data-pavan/TrainingDataset.csv` |
| `git clone` asked for a password | Wrong repository name in the URL | Cloned the public repo with the correct name (no login needed) |
| `No module named 'numpy'` | `pyspark.ml` needs numpy, which pip does not install with pyspark | Added `numpy<2.0` to `requirements.txt` |
| `No module named 'distutils'` | Python 3.12 removed `distutils`, which PySpark 3.5.1 still imports | Added `setuptools` to `requirements.txt` |
| `permission denied ... docker.sock` | The user was added to the `docker` group, but the session was not refreshed | Ran `newgrp docker` |
| `openjdk-17-jre-headless has no installation candidate` | `python:3.10-slim` moved to Debian trixie, which has no Java 17 | Pinned the base image to `python:3.10-slim-bookworm` |
| Docker build context 455 MB | The `venv/` folder was being copied into the build | Added `venv/` to `.dockerignore` |
| `No space left on device` during `docker build` | Default 8 GB root volume | Increased the EBS volume to 20 GB and ran `growpart` / `resize2fs` |

## Optional: run everything locally

```bash
pip install -r requirements.txt     # needs Java 11 or 17 installed
spark-submit --master "local[4]" train.py TrainingDataset.csv ValidationDataset.csv model
python predict.py ValidationDataset.csv
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: pipeline_utils` on EMR | Add `--py-files pipeline_utils.py` to `spark-submit`. |
| `AccessDenied` reading S3 from EC2 | Attach `LabInstanceProfile` under EC2 > Actions > Security > Modify IAM role. |
| `JAVA_HOME is not set` / Java gateway error | `sudo apt-get install -y openjdk-17-jre-headless`. |
| Prediction gets killed on EC2 | Instance is too small; use `t2.medium` / `t3.medium` or larger. |
| Test file has different headers or separator | `pipeline_utils.py` matches headers ignoring case, spaces, quotes and underscores, and detects `,` vs `;`. |
