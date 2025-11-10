# Learn the Basics

Most AI workflows involve working with data, defining agents, optimizing agent parameters,
and deploying trained agents. This guide introduces you to a complete workflow implemented
in Afnio, with links to learn more about each concept.

We’ll use a real-world sentiment classification task—automatically detecting positive,
neutral, or negative feedback in enterprise support emails—to demonstrate how to create
variables, build agents, manage datasets, and run optimization loops using Afnio’s
modular API.

This guide assumes you are comfortable with Python and have a basic understanding of AI
or machine learning concepts.

## How to Use this Guide

If you're familiar with deep learning frameworks like PyTorch, check out the
[0. Quickstart](../../quickstart/facility_support_sentiment) first to quickly
familiarize yourself with Afnio's API.

If you're new to deep learning frameworks, head right into the first section of
our step-by-step guide: [1. Tensors](variables).

```{toctree}
:maxdepth: 1

0. QuickStart <../../quickstart/facility_support_sentiment>
1. Variables <variables>
2. Datasets and DataLoaders <datasets_and_dataloaders>
3. Build the Agent or Workflow <build_agent_workflow>
4. Automatic Differentiation <automatic_differentiation>
5. Optimization Loop <optimization_loop>
6. Trainer <trainer>
7. Save, Load and Use Agent <save_load_use_agent>
```
