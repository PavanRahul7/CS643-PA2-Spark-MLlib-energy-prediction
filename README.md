# CS 643 Programming Assignment 2: Energy Consumption Prediction (Spark MLlib on AWS)

Parallel model training on a 4-node EMR Spark cluster, a single-EC2 prediction app, and a Docker image of the prediction app.

## Files

| File | Purpose |
|---|---|
| `train.py` | Parallel training on the Spark cluster. Tries 4 MLlib algorithms with small parameter grids, scores each on the validation set, and saves the best `PipelineModel`. |
| `predict.py` | Prediction app. Loads the saved model, reads the test CSV given on the command line, prints RMSE. |
| `pipeline_utils.py` | Shared CSV loading (header cleanup, type casting) and feature pipeline (StringIndexer, OneHotEncoder, VectorAssembler). |
| `Dockerfile`, `requirements.txt` | Prediction container (Python 3.10, OpenJDK 17, PySpark 3.5.1, trained model). |
| `model/` | The trained model (about 200 KB), so the Docker image can be built straight from the repo. |

## Algorithms and results

All are lightweight: 800 training rows, shallow trees (GBT depth 3), small forests, closed-form or IRLS linear solvers. The whole training run takes about 1 to 2 minutes.

| Algorithm | Why it was tried | Best validation RMSE |
|---|---|---|
| GeneralizedLinearRegression (Gaussian, identity link, IRLS solver) | Linear model fitted by iteratively reweighted least squares; gives coefficient standard errors and p-values | **0.0137 (selected)** |
| LinearRegression (ElasticNet grid) | Baseline the assignment asks you to start with | 0.0137 |
| GBTRegressor (depth 3, up to 100 iterations) | Boosted trees, captures non-linear effects | 92.6 |
| RandomForestRegressor (30 to 60 trees, depth 10) | Bagged trees, low variance | 202.6 |

**Why the linear models win:** the energy target in this dataset is an exact linear formula of the features (about 2050 + 0.05 x sqft + 10 x occupants + 20 x appliances - 5 x temp, +500 Industrial, -500 Residential, -50 Weekend). The 0.0137 RMSE is just the 2-decimal rounding in the CSV. Tree models approximate a straight line with steps, so they do far worse. `train.py` still runs all four so the report can show the comparison, and it picks the winner automatically. FMRegressor (factorization machines) was also tried and dropped: it could not fit the un-centred target in a reasonable number of iterations (RMSE 675+).

---

## Step-by-step setup and execution

These steps assume an AWS Academy Learner Lab or a normal AWS account in `us-east-1`. Replace `YOUR-BUCKET`, `YOUR-KEY.pem`, `YOUR-DOCKERHUB-USER` and `YOUR-GITHUB-USER` with your own values.

### Step 0. Push the code to GitHub

```bash
cd energy-prediction
git init
git add .
git commit -m "CS643 PA2: Spark MLlib energy prediction"
git branch -M main
git remote add origin https://github.com/YOUR-GITHUB-USER/cs643-energy-prediction.git
git push -u origin main
```

### Step 1. Create an S3 bucket and upload data and code

In the AWS console: **S3 > Create bucket**, name it e.g. `YOUR-BUCKET`, keep defaults. Upload:

- `TrainingDataset.csv`
- `ValidationDataset.csv`
- `train.py`
- `pipeline_utils.py`

Or from a terminal with the AWS CLI configured:

```bash
aws s3 mb s3://YOUR-BUCKET
aws s3 cp TrainingDataset.csv   s3://YOUR-BUCKET/data/
aws s3 cp ValidationDataset.csv s3://YOUR-BUCKET/data/
aws s3 cp train.py              s3://YOUR-BUCKET/code/
aws s3 cp pipeline_utils.py     s3://YOUR-BUCKET/code/
```

### Step 2. Create a key pair

**EC2 > Key pairs > Create key pair**, name `YOUR-KEY`, type RSA, format `.pem`. Download it, then on your laptop:

```bash
chmod 400 YOUR-KEY.pem
```

### Step 3. Create the 4-node EMR Spark cluster

**EMR > Clusters > Create cluster**:

1. **Name:** `cs643-pa2`
2. **Release:** latest `emr-7.x` (includes Spark 3.5).
3. **Application bundle:** Spark (Hadoop is included).
4. **Cluster configuration:** Uniform instance groups.
   - Primary: 1 x `m5.xlarge`
   - Core: 3 x `m5.xlarge`
   - Task: remove it (0 instances)
   - This gives the required **4 EC2 instances**.
5. **Networking:** default VPC and subnet.
6. **Security configuration and EC2 key pair:** choose `YOUR-KEY`.
7. **IAM roles:**
   - Learner Lab: Service role `EMR_DefaultRole`, instance profile `EMR_EC2_DefaultRole`.
   - Own account: let EMR create the default roles.
8. Click **Create cluster** and wait until the status is **Waiting** (about 8 to 12 minutes).

Then open SSH: click the cluster > **Properties / Network and security > EC2 security groups > Primary node** security group > **Edit inbound rules > Add rule**: SSH, port 22, source **My IP**.

### Step 4. Run parallel training on the cluster

Copy the primary node's **Public DNS** from the cluster summary page, then:

```bash
ssh -i YOUR-KEY.pem hadoop@ec2-xx-xx-xx-xx.compute-1.amazonaws.com
```

On the primary node:

```bash
aws s3 cp s3://YOUR-BUCKET/code/train.py .
aws s3 cp s3://YOUR-BUCKET/code/pipeline_utils.py .

spark-submit \
  --master yarn \
  --deploy-mode client \
  --num-executors 3 \
  --executor-cores 2 \
  --executor-memory 2g \
  --py-files pipeline_utils.py \
  train.py \
  s3://YOUR-BUCKET/data/TrainingDataset.csv \
  s3://YOUR-BUCKET/data/ValidationDataset.csv \
  s3://YOUR-BUCKET/model
```

What you should see at the end:

```
===== Best model per algorithm (validation RMSE) =====
GeneralizedLinearRegression  RMSE=    0.0137 ...
LinearRegression             RMSE=    0.0137 ...
GBTRegressor                 RMSE=   92.6369 ...
RandomForestRegressor        RMSE=  202.5637 ...

Selected model: GeneralizedLinearRegression {'regParam': 0.0}  validation RMSE = 0.0137
Model saved to s3://YOUR-BUCKET/model
```

**Proof of parallel training (take screenshots for the report):**

- While the job runs, in a second SSH session: `yarn node -list` (shows the 3 core nodes) and `yarn application -list`.
- In the EMR console: cluster > **Applications > Spark History Server** > your app > **Executors** tab. It lists executors on several different hosts.
- The job also prints `Spark master: yarn, default parallelism: N` at the start.

Check the model was written, then **terminate the cluster** (EMR bills while it runs):

```bash
aws s3 ls s3://YOUR-BUCKET/model/
exit
```

EMR console > select cluster > **Terminate**.

### Step 5. Prediction on a single EC2 instance (without Docker)

**EC2 > Launch instance**:

- AMI: **Ubuntu Server 24.04 LTS**
- Type: `t3.medium` (2 vCPU, 4 GB RAM; `t2.micro` is too small for Spark)
- Key pair: `YOUR-KEY`
- Security group: allow SSH (22) from My IP
- **Advanced details > IAM instance profile:** `LabInstanceProfile` (Learner Lab) or a role with S3 read access, so the instance can read your bucket.

Connect and set up:

```bash
ssh -i YOUR-KEY.pem ubuntu@<EC2-PUBLIC-DNS>

sudo apt-get update
sudo apt-get install -y openjdk-17-jre-headless python3-venv python3-pip git unzip
# AWS CLI v2
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip
unzip -q awscliv2.zip && sudo ./aws/install

git clone https://github.com/YOUR-GITHUB-USER/cs643-energy-prediction.git
cd cs643-energy-prediction

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Get the model trained on the cluster (replaces the copy in the repo)
rm -rf model
aws s3 cp s3://YOUR-BUCKET/model ./model --recursive

# Test file (use the validation file for your own testing)
aws s3 cp s3://YOUR-BUCKET/data/ValidationDataset.csv .

python predict.py ValidationDataset.csv
```

Expected output:

```
Model: GeneralizedLinearRegressionModel
Rows evaluated: 200
RMSE: 0.0137
```

The TA runs it the same way with their file: `python predict.py /path/to/TestDataset.csv`. An optional second argument gives a different model folder: `python predict.py TestDataset.csv /path/to/model`.

### Step 6. Build the Docker image and push to Docker Hub

On the same EC2 instance (inside the repo folder, with the cluster model in `./model`):

```bash
sudo apt-get install -y docker.io
sudo systemctl enable --now docker
sudo usermod -aG docker ubuntu   # then log out and SSH back in so this takes effect
```

After reconnecting:

```bash
cd cs643-energy-prediction
docker build -t YOUR-DOCKERHUB-USER/cs643-energy-predict:latest .
docker login                     # Docker Hub username + access token
docker push YOUR-DOCKERHUB-USER/cs643-energy-predict:latest
```

Your Docker Hub link: `https://hub.docker.com/r/YOUR-DOCKERHUB-USER/cs643-energy-predict`

Commit the cluster-trained model so GitHub matches the image:

```bash
git add model && git commit -m "Model trained on EMR cluster" && git push
```

### Step 7. Run the prediction with Docker

The test file lives on the host, so mount its folder into the container with `-v` and pass the in-container path:

```bash
mkdir -p ~/testdata
cp ValidationDataset.csv ~/testdata/

sudo docker run --rm -v ~/testdata:/data \
  YOUR-DOCKERHUB-USER/cs643-energy-predict:latest /data/ValidationDataset.csv
```

Same expected output (`RMSE: 0.0137`). To prove the image is self-contained, run it on a fresh EC2 instance that only has Docker installed: `docker pull YOUR-DOCKERHUB-USER/cs643-energy-predict:latest`, then the same `docker run` command.

For the TA (any machine):

```bash
sudo docker run --rm -v /folder/with/testfile:/data \
  YOUR-DOCKERHUB-USER/cs643-energy-predict:latest /data/TestDataset.csv
```

### Step 8. Clean up

Terminate the prediction EC2 instance once you have your screenshots. Keep the S3 bucket until grading is done.

---

## Optional: run everything locally first

```bash
pip install pyspark==3.5.1          # needs Java 11 or 17 installed
spark-submit --master "local[4]" train.py TrainingDataset.csv ValidationDataset.csv model
python predict.py ValidationDataset.csv
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: pipeline_utils` on EMR | You left out `--py-files pipeline_utils.py`. |
| `AccessDenied` reading S3 from EC2 | Attach `LabInstanceProfile` (or an S3 read role) under EC2 > Actions > Security > Modify IAM role. |
| `JAVA_HOME is not set` / Java gateway error | `sudo apt-get install -y openjdk-17-jre-headless`. |
| Prediction gets killed on EC2 | Instance is too small; use `t3.medium` or larger. |
| `permission denied ... docker.sock` | Use `sudo docker ...` or log out and back in after `usermod`. |
| Test file has slightly different headers | `pipeline_utils.py` matches headers ignoring case, spaces, quotes and underscores. |
