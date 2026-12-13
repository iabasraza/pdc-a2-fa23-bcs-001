# PDC Assignment 2 — FA23-BCS-001

The Kaggle script fine-tunes ImageNet-pretrained ResNet-50 on the student-specific Food-101 split. The original images stay mounted on Kaggle. The first run trains for 15 epochs on 70,700 images and logs a full epoch on one GPU and on two GPUs. Both training paths evaluate top-1 accuracy on the same 20,200 held-out images. Retraining uses the accepted checkpoint, the pushed CSV labels, and 30,000 replay samples drawn from the original training split.

```mermaid
flowchart TD
    Push["GitHub batch push"] --> Jenkins["Jenkins Freestyle"]
    Jenkins --> Batch["Private Kaggle batch dataset"]
    Batch --> Train["Kaggle T4 ×2 training"]
    Food["Kaggle Food-101"] --> Train
    Checkpoint["Private checkpoint dataset"] --> Train
    Train --> Gate{"Candidate accuracy higher?"}
    VM["EC2 app /accuracy"] --> Gate
    Gate -->|Yes| Publish["Publish checkpoint and Docker tags"]
    Publish --> VM
    Gate -->|No| Reject["Log model rejected"]
```

## First full run

1. Use an EC2 VM with at least 4 GB of RAM for Jenkins and the app together. Install Docker, Python 3 and a current Kaggle CLI. Grant the Jenkins user access to Docker. Keep the GitHub repository under the assignment name `pdc-a2-fa23-bcs-001` and create the public Docker Hub repository `fa23-bcs-001-food101`.
2. Configure `KAGGLE_KERNEL` as a new private script slug, such as `abbasraza1180/pdc-food101-training`, to preserve the existing smoke-test notebook. Set `KAGGLE_BATCH_DATASET` and `KAGGLE_CHECKPOINT_DATASET` to two private dataset IDs in the same account. Create the batch dataset once using a folder with a `dataset-metadata.json` and a placeholder text file. The baseline build creates the checkpoint dataset if absent, or versions an existing dataset after the accuracy gate accepts the model.
3. Configure the environment variables below and run `bash ci/jenkins.sh --baseline` from a checkout on EC2. With no Jenkins build number this publishes `build-0` and `latest`. This requires Kaggle phone verification, GPU quota, and internet for the ImageNet weights. Save the Kaggle logs, including epoch times and test accuracy, for the report.

If the [Kaggle baseline notebook](https://www.kaggle.com/code/abbasraza1180/pdc-food101-baseline) has already completed, download its `model.pt` and `metrics.json` to the same directory on EC2 and use `bash ci/jenkins.sh --baseline-output /path/to/kaggle-output`. This reuses the saved `build-0` model and creates the initial checkpoint dataset. Preserve `speedup.json` and the run log for the report.

| Variable | Value |
| --- | --- |
| `KAGGLE_KERNEL` | Kaggle owner/script slug |
| `KAGGLE_BATCH_DATASET` | Private Kaggle owner/batch dataset slug |
| `KAGGLE_CHECKPOINT_DATASET` | Private Kaggle owner/checkpoint dataset slug |
| `KAGGLE_API_TOKEN` | Jenkins secret text for Kaggle CLI authentication |
| `DOCKERHUB_USER` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Jenkins secret text for Docker Hub push |
| `APP_URL` | Running app URL reachable from Jenkins, such as `http://127.0.0.1:8000` |
| `APP_PORT` | Host port, defaults to 8000 |

On Kaggle, the script finds the official Food-101 folder containing `meta/` and `images/` and uses Appendix A to emit the split manifests. `ci/stage_kaggle.py` bundles the split and student config into the uploaded script and sets the run-specific datasets. Kaggle provides the GPU T4 ×2 accelerator via `--accelerator NvidiaTeslaT4`.

## VM bootstrap

On a fresh Ubuntu 24.04 VM, run `sudo bash deploy/bootstrap-ubuntu.sh` or use the script as EC2 user data. It installs Docker, Java 21, Jenkins LTS, and Kaggle CLI in `/opt/pdc-tools`, with `kaggle` available in `/usr/local/bin`. It adds Jenkins and the Ubuntu user to the Docker group. Log in again before using Docker as the Ubuntu user. The script contains no credentials; configure the Jenkins credentials separately.

The lab uses private datasets `abbasraza1180/pdc-food101-batch` and `abbasraza1180/pdc-food101-checkpoint`. Keep downloaded models, timing evidence, and local deployment state under the ignored `artifacts/` directory.

`deploy/jenkins-job.xml` defines the Freestyle job for this repository. Install the Git, GitHub, Credentials Binding, and Plain Credentials plugins, then create secret text credentials with IDs `kaggle-api-token` and `dockerhub-token` before importing the job. Its Docker Hub namespace is `sarz001`; if the GitHub repository is private, add a read credential to the SCM configuration before the first build.

## Jenkins and grading

The deployed lab uses the existing `PDCJenkins` EC2 instance in `ap-southeast-2` (Sydney). The app is at `http://13.236.136.142:8000`, and the new Freestyle job is at `http://13.236.136.142:8080/job/Food101/`. The original `PDCJenkins` job is preserved. Docker Hub repository: `sarz001/fa23-bcs-001-food101`, with baseline tags `build-0` and `latest`. The baseline reports accuracy `0.8298019801980198` and training time `128.72` minutes; the time exceeds the rubric's 90-minute upper bound.

Jenkins uses the supplied Kaggle account API token in credential ID `kaggle-api-token`. Renew it according to its expiration in Kaggle settings. Jenkins stores both service tokens encrypted; they are not committed to this repository.

The `data/batch_rehearsal_01.csv` rehearsal contains 1,000 IDs from the original training split, spanning all 101 classes. Food101 build #4 completed five retraining epochs and test evaluation in 24.27 minutes on two GPUs (26.41 minutes for the full Jenkins build). Candidate accuracy was `0.8255940594059406`, below the baseline's `0.8298019801980198`, so the build finished successfully with `model rejected`. The served `build-0` metrics and Docker image digests stayed unchanged, and no `build-4` image was published. The original baseline notebook, checkpoint, and timing evidence remain the Part-I submission evidence.

Use a Freestyle job with Git SCM pointing at `main`, the **GitHub hook trigger for GITScm polling**, credential bindings for both tokens, and an Execute shell step running `bash ci/jenkins.sh`. Keep concurrent builds disabled. Point the GitHub webhook at `http://<jenkins-ip>:8080/github-webhook/`. To meet the rubric, Jenkins needs anonymous read and the instructor needs collaborator access to push the grading batch.

For a rehearsal, use IDs from the baseline `train.txt` output in a CSV under `data/` with the header `image_id,label`. Commit and push that file by itself. Verify the webhook build and its console output. On improvement the app and both Docker tags should reflect the new build; on rejection their values should remain unchanged.

```sh
curl http://EC2_IP:8000/accuracy
curl -F image=@food.jpg http://EC2_IP:8000/predict
```

Use the live results for the report with the sections **Architecture**, **Jenkins**, **Dockerfile**, **Console log**, and **Speedup**. Capture at least eight real screenshots across the Kaggle run, Jenkins config and console, Docker Hub and EC2 endpoints. Submit the PDF as `FA23-BCS-001.pdf` and use the submission form in the handout.

## Image upload interface

Open [the deployed Flask app](http://13.236.136.142:8000/) to upload an image and view its prediction, confidence, server prediction time, live model accuracy, and model version. The assignment APIs remain unchanged: `GET /accuracy` returns the required metrics JSON, and `POST /predict` accepts the multipart field `image` and returns `label` and `confidence`. Images are processed in memory and are not saved or used for retraining.

The interface image is tagged `ui-build-0` and `latest`; it packages the exact original baseline checkpoint and metrics, so the model still reports `build-0`. The original `build-0` image remains available. Future accepted Jenkins builds include the interface through the repository Dockerfile.

The displayed 2.03× speedup is the original training benchmark: 1,048.78 seconds per epoch on one GPU versus 517.02 seconds on two GPUs. `app/training_benchmark.json` preserves those measurements; `/model-info` supplies them alongside the served model metrics. This is not a GPU inference benchmark: the existing EC2 app runs inference on CPU. The `X-Prediction-Time-Ms` response header measures decoding, preprocessing, and inference, excluding network transfer. Retraining and its accuracy gate still follow the assignment: a candidate with equal or lower held-out accuracy is rejected and the deployed model remains unchanged.

## Submission report

[FA23-BCS-001.pdf](output/pdf/FA23-BCS-001.pdf) is the final six-page report with the five required sections and nine genuine screenshot figures. It uses the original baseline and the completed rejection-path rehearsal.
