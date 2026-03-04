# Qwen Inference CDK (Python)

This project deploys:

- A SageMaker real-time endpoint for `Qwen/Qwen3.5-35B-A3B`
- Application Auto Scaling for the endpoint variant
- An API Gateway REST API that invokes the SageMaker endpoint directly

## Files

- `app.py`: CDK app entrypoint
- `qwen_inference_stack.py`: Stack definition
- `requirements.txt`: Python dependencies
- `cdk.json`: CDK app config

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Bootstrap

```bash
cdk bootstrap
```

## Deploy

You must provide a current, region-specific SageMaker LMI/DJL image URI:

```bash
cdk deploy --parameters LmiImageUri=763104351884.dkr.ecr.us-east-1.amazonaws.com/djl-inference:<current-tag>
```

Optional parameters:

- `ModelId` (default: `Qwen/Qwen3.5-35B-A3B`)
- `InstanceType` (default: `ml.p4d.24xlarge`)
- `InitialInstanceCount` (default: `1`)
- `MinCapacity` (default: `1`)
- `MaxCapacity` (default: `4`)
- `TargetInvocationsPerInstance` (default: `1`)

## Notes

- This design uses synchronous API Gateway to SageMaker invocation.
- Large generations can exceed API Gateway timeouts; if you expect long-running requests, use SageMaker Asynchronous Inference instead.
- Validate the selected instance type and container tag before production deployment.
