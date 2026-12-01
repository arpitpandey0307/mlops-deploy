from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator


with DAG(
    dag_id="hello_airflow",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["learning"],
) as dag:

    hello = BashOperator(
        task_id="say_hello",
        bash_command="echo 'Hello from Apache Airflow!'",
    )