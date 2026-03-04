from constructs import Construct
import aws_cdk as cdk
from aws_cdk import (
    CfnOutput,
    CfnParameter,
    RemovalPolicy,
    Stack,
    aws_apigateway as apigateway,
    aws_applicationautoscaling as applicationautoscaling,
    aws_iam as iam,
    aws_logs as logs,
    aws_sagemaker as sagemaker,
)


class QwenInferenceStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        model_id = CfnParameter(
            self,
            "ModelId",
            type="String",
            default="Qwen/Qwen3.5-35B-A3B",
            description="Hugging Face model ID to deploy.",
        )

        lmi_image_uri = CfnParameter(
            self,
            "LmiImageUri",
            type="String",
            description=(
                "Region-specific SageMaker LMI/DJL image URI. "
                "Example: 763104351884.dkr.ecr.<region>.amazonaws.com/djl-inference:<tag>"
            ),
        )

        instance_type = CfnParameter(
            self,
            "InstanceType",
            type="String",
            default="ml.p4d.24xlarge",
            description="SageMaker instance type. Use a large GPU instance for Qwen3.5-35B-A3B.",
        )

        initial_instance_count = CfnParameter(
            self,
            "InitialInstanceCount",
            type="Number",
            default=1,
            min_value=1,
        )

        min_capacity = CfnParameter(
            self,
            "MinCapacity",
            type="Number",
            default=1,
            min_value=1,
        )

        max_capacity = CfnParameter(
            self,
            "MaxCapacity",
            type="Number",
            default=4,
            min_value=1,
        )

        target_invocations_per_instance = CfnParameter(
            self,
            "TargetInvocationsPerInstance",
            type="Number",
            default=1,
            min_value=1,
            description=(
                "Target value for SageMakerVariantInvocationsPerInstance. "
                "This metric is per minute."
            ),
        )

        endpoint_name = f"{self.stack_name.lower()}-qwen35-a3b"

        sagemaker_execution_role = iam.Role(
            self,
            "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role used by the SageMaker endpoint container.",
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")
            ],
        )

        sagemaker_execution_role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "cloudwatch:PutMetricData",
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                resources=["*"],
            )
        )

        model = sagemaker.CfnModel(
            self,
            "QwenModel",
            execution_role_arn=sagemaker_execution_role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=lmi_image_uri.value_as_string,
                environment={
                    "HF_MODEL_ID": model_id.value_as_string,
                    "TENSOR_PARALLEL_DEGREE": "max",
                    "OPTION_ROLLING_BATCH": "vllm",
                    "OPTION_DTYPE": "fp16",
                    "OPTION_TRUST_REMOTE_CODE": "true",
                    "OPTION_MAX_MODEL_LEN": "32768",
                    "OPTION_MAX_ROLLING_BATCH_SIZE": "8",
                    "SAGEMAKER_MODEL_SERVER_TIMEOUT": "3600",
                },
            ),
            enable_network_isolation=False,
            model_name=f"{endpoint_name}-model",
        )

        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "QwenEndpointConfig",
            endpoint_config_name=f"{endpoint_name}-config",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    variant_name="AllTraffic",
                    model_name=model.attr_model_name,
                    initial_instance_count=initial_instance_count.value_as_number,
                    instance_type=instance_type.value_as_string,
                    initial_variant_weight=1.0,
                    volume_size_in_gb=512,
                    model_data_download_timeout_in_seconds=3600,
                    container_startup_health_check_timeout_in_seconds=3600,
                )
            ],
        )
        endpoint_config.add_dependency(model)

        endpoint = sagemaker.CfnEndpoint(
            self,
            "QwenEndpoint",
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_config.attr_endpoint_config_name,
        )
        endpoint.add_dependency(endpoint_config)

        scalable_target = applicationautoscaling.CfnScalableTarget(
            self,
            "QwenVariantScalableTarget",
            service_namespace="sagemaker",
            scalable_dimension="sagemaker:variant:DesiredInstanceCount",
            resource_id=f"endpoint/{endpoint_name}/variant/AllTraffic",
            min_capacity=min_capacity.value_as_number,
            max_capacity=max_capacity.value_as_number,
        )
        scalable_target.add_dependency(endpoint)

        scaling_policy = applicationautoscaling.CfnScalingPolicy(
            self,
            "QwenTargetTrackingPolicy",
            policy_name=f"{endpoint_name}-target-tracking",
            policy_type="TargetTrackingScaling",
            service_namespace="sagemaker",
            scalable_dimension="sagemaker:variant:DesiredInstanceCount",
            resource_id=scalable_target.resource_id,
            target_tracking_scaling_policy_configuration=applicationautoscaling.CfnScalingPolicy.TargetTrackingScalingPolicyConfigurationProperty(
                predefined_metric_specification=applicationautoscaling.CfnScalingPolicy.PredefinedMetricSpecificationProperty(
                    predefined_metric_type="SageMakerVariantInvocationsPerInstance"
                ),
                target_value=target_invocations_per_instance.value_as_number,
                scale_in_cooldown=600,
                scale_out_cooldown=300,
            ),
        )
        scaling_policy.add_dependency(scalable_target)

        api_invoke_role = iam.Role(
            self,
            "ApiGatewayInvokeSageMakerRole",
            assumed_by=iam.ServicePrincipal("apigateway.amazonaws.com"),
            description="Allows API Gateway to invoke the SageMaker endpoint.",
        )

        api_invoke_role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=[
                    f"arn:{cdk.Aws.PARTITION}:sagemaker:{cdk.Aws.REGION}:{cdk.Aws.ACCOUNT_ID}:endpoint/{endpoint_name}"
                ],
            )
        )

        api_access_logs = logs.LogGroup(
            self,
            "ApiAccessLogs",
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.DESTROY,
        )

        api = apigateway.RestApi(
            self,
            "InferenceApi",
            rest_api_name="QwenInferenceApi",
            description="REST facade in front of the SageMaker Qwen endpoint",
            deploy_options=apigateway.StageOptions(
                stage_name="prod",
                metrics_enabled=True,
                logging_level=apigateway.MethodLoggingLevel.INFO,
                data_trace_enabled=False,
                access_log_destination=apigateway.LogGroupLogDestination(api_access_logs),
                access_log_format=apigateway.AccessLogFormat.json_with_standard_fields(),
            ),
            default_cors_preflight_options=apigateway.CorsOptions(
                allow_origins=apigateway.Cors.ALL_ORIGINS,
                allow_methods=["POST", "OPTIONS"],
            ),
        )

        invoke_resource = api.root.add_resource("invoke")

        sagemaker_integration = apigateway.AwsIntegration(
            service="runtime.sagemaker",
            path=f"endpoints/{endpoint_name}/invocations",
            integration_http_method="POST",
            options=apigateway.IntegrationOptions(
                credentials_role=api_invoke_role,
                passthrough_behavior=apigateway.PassthroughBehavior.NEVER,
                request_templates={
                    "application/json": "$input.body",
                },
                integration_responses=[
                    apigateway.IntegrationResponse(
                        status_code="200",
                        response_templates={
                            "application/json": "$input.body",
                        },
                    )
                ],
            ),
        )

        invoke_resource.add_method(
            "POST",
            sagemaker_integration,
            method_responses=[
                apigateway.MethodResponse(status_code="200"),
            ],
        )

        CfnOutput(
            self,
            "SageMakerEndpointName",
            value=endpoint_name,
        )

        CfnOutput(
            self,
            "InvokeUrl",
            value=f"{api.url}invoke",
        )

        CfnOutput(
            self,
            "ExampleRequestBody",
            value='{"inputs":"Write a short summary of sparse MoE models.","parameters":{"max_new_tokens":256,"temperature":0.7}}',
        )
