import os
import subprocess
from enum import Enum

import boto3
import polars as pl
from botocore.exceptions import (
    NoCredentialsError,
    PartialCredentialsError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from pyspark.sql import DataFrame, SparkSession

load_dotenv()


class DeploymentNamesBedrock(Enum):
    """Available Bedrock model deployment IDs. For the full list, see the AWS Bedrock console."""

    CLAUDE_4_6_SONNET = "eu.anthropic.claude-sonnet-4-6"  # Change to `us` for US regions.
    CLAUDE_4_5_HAIKU = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"


def get_spark() -> SparkSession:
    """
    Initialize a Spark session on the default Databricks cluster (DSRC-general).
    Use for BibDB queries and general PySpark work.

    :return: A SparkSession object for using the Spark DataFrame API.
    :rtype: SparkSession
    """
    try:
        from databricks.connect import DatabricksSession

        return DatabricksSession.builder.profile("DEFAULT").getOrCreate()
    except ImportError:
        return SparkSession.builder.getOrCreate()


def get_spark_gpu() -> SparkSession:
    """
    Initialize a Spark session on the GPU cluster (g4dn.4xlarge T4).
    Use only for embedding inference and GPU-accelerated workloads — not for
    general PySpark or BibDB queries (higher cost, worse for CPU-bound tasks).

    :return: A SparkSession object connected to the GPU cluster.
    :rtype: SparkSession
    """
    try:
        from databricks.connect import DatabricksSession

        return DatabricksSession.builder.profile("GPU").getOrCreate()
    except ImportError:
        return SparkSession.builder.getOrCreate()


def get_latest_ani(spark: SparkSession) -> DataFrame:
    """
    Get the latest version of the BibDB table.

    :param spark: Spark entry point.
    :type spark: SparkSession

    :return: BibDB table from `<metastore>` metastore.
    :rtype: pyspark.sql.DataFrame
    """
    anis = []
    # Must use `<metastore>` as `bibdb` does not have mount points configured for external access.
    spark.sql("USE <metastore>")

    for _, row in spark.sql("SHOW TABLES").toPandas().iterrows():
        if "ani_2" in row.tableName and "open" not in row.tableName:
            anis.append(row.tableName)
    print(f"Latest: <metastore>.{anis[-1]}.")
    return spark.read.table(f"<metastore>.{anis[-1]}")


def aws_sso_refresh(aws_profile_name: str):
    """
    Refresh the SSO credentials.

    :param aws_profile_name: Your configured AWS profile name, e.g. 'default'.
    :type aws_profile_name: str
    """
    try:
        dev = boto3.Session(profile_name=aws_profile_name)
        sts_client = dev.client("sts")
        sts_client.get_caller_identity()
    except (
        NoCredentialsError,
        PartialCredentialsError,
        UnauthorizedSSOTokenError,
        TokenRetrievalError,
    ):
        print("SSO login is invalid or expired. (Re-)authorizing...")
        subprocess.run(
            ["aws", "sso", "login", "--profile", aws_profile_name],
            check=True,
            shell=False,
            env=os.environ.copy(),
        )


def yield_llm_client(
    deployment_name: DeploymentNamesBedrock,
    aws_profile_name: str = None,
    aws_region_name: str = "eu-west-1",
    aws_sso_check: bool = True,
    **kwargs,
) -> ChatBedrockConverse:
    """
    Return a chat model for requests.

    :param deployment_name: LLM deployment name.
    :type deployment_name: deploymentNamesBedrock

    :param aws_profile_name: Configured AWS profile name, e.g. 'default'.
    :type aws_profile_name: str

    :param aws_region_name: AWS region to use (can affect model availability).
    :type aws_region_name: str

    :param aws_sso_check: Whether to check if the SSO credentials are (still) valid.
    :type aws_sso_check: bool

    :return: A chat model based on the Bedrock Converse API.
    :rtype: langchain_aws.ChatBedrockConverse
    """
    assert aws_profile_name is not None, (
        "aws_profile_name must be provided for Bedrock models."
    )
    if aws_sso_check:
        aws_sso_refresh(aws_profile_name)
    return ChatBedrockConverse(
        model=deployment_name.value,
        region_name=aws_region_name,
        credentials_profile_name=aws_profile_name,
        **kwargs,
    )
