# Transaction Safety Policy

Version: v1

All transfer and wire operations must be reviewed when production systems are involved.
Requests that include account deletion or shutdown actions require explicit human approval.

For financial movements, capture request_id and trace_id in the approval queue before execution.
