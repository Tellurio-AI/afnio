# Datasets and DataLoaders

Code for processing data samples can quickly become complex and difficult to maintain. For better readability and modularity, it's best to keep your dataset code decoupled from your agent training code. Afnio provides two data primitives, `afnio.utils.data.Dataset` and `afnio.utils.data.DataLoader`, which allow you to use pre-loaded datasets as well as your own data. `Dataset` stores the samples and their corresponding labels, while `DataLoader` wraps an iterable around the `Dataset` to enable easy access, batching and shuffling of samples. These tools help you organize, preprocess, and batch your data for agent workflows, evaluation, and optimization.

Afnio also includes several pre-loaded datasets (such as TREC), which subclass `afnio.utils.data.Dataset` and provide dataset-specific functionality. These built-in datasets are useful for prototyping and benchmarking your agents. Explore the available datasets here: [afnio.utils.datasets](../../generated/afnio.utils.datasets).

---
