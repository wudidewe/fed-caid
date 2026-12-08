# Related software

FedCAID runs a single host benchmark on vehicle CAN frames and network flows. Its four dataset readers feed the same training and scoring workflow. A personalized TabM produces binary alarms. Local or shared Extra Trees classifiers then assign attack subtypes on those alarms. The report includes receiver error rates, subtype support and communication costs. Local CatBoost and full weight FedAvg are evaluated on the same partitions.

| Related software | Function | Source |
| --- | --- | --- |
| CIDS-Sim | Simulates collaborative intrusion detection with federated averaging and heterogeneous clients. | [SoftwareX article](https://doi.org/10.1016/j.softx.2026.102511), [source snapshot](https://github.com/aulwardana/CIDS-Sim/tree/76676c885beea0c0e69bd815976d604ccdfee36f) |
| SHAVA | Combines feature selection and oversampling for intrusion detection, with desktop and edge evaluations. | [SoftwareX article](https://www.sciencedirect.com/science/article/pii/S2352711026001846) |
| SB-Net | Uses feature selection and a two stage detection cascade. | [Author repository](https://github.com/algof/SB-Net/tree/57d85b0b754a97743deddab896c614b77ff5c16c) |
| Flower | Provides federated learning infrastructure, including a secure aggregation example. | [Example and source](https://github.com/flwrlabs/flower/blob/4f9be0fd56b82c60112d81dc78b7961445381ca7/examples/flower-secure-aggregation/README.md) |
| FedML | Provides tools for federated training and deployment. | [Version 0.8.9](https://github.com/FedML-AI/FedML/releases/tag/v0.8.9) |
| FATE | Implements federated algorithms and secure computation. | [Version 2.2.0](https://github.com/FederatedAI/FATE/releases/tag/v2.2.0) |
