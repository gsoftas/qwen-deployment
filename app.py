#!/usr/bin/env python3
import os

import aws_cdk as cdk

from qwen_inference_stack import QwenInferenceStack


app = cdk.App()

QwenInferenceStack(
    app,
    "QwenInferenceStack",
    env=cdk.Environment(
        account=os.getenv("CDK_DEFAULT_ACCOUNT"),
        region=os.getenv("CDK_DEFAULT_REGION"),
    ),
)

app.synth()
