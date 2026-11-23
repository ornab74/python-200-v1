# Week 8 Warmup

## Part 1: Cloud Concepts

### Cloud Concepts Question 1

The core model is pay as you go. A company rents computing power and storage when it needs them instead of buying servers up front and paying to maintain them even when they are idle.

### Cloud Concepts Question 2

Vertical scaling makes one machine more powerful by adding resources such as RAM or a faster GPU. I would use it when a training job needs more memory than its current machine has.

Horizontal scaling adds more machines and divides the work among them. I would use it when a web service needs several instances to handle a sudden increase in traffic.

1. The viral web app needs horizontal scaling because many instances can share the jump from 1,000 to 100,000 users.
2. The model training job needs vertical scaling because the existing job needs one machine with a stronger GPU and more RAM.
3. The file pipeline needs horizontal scaling because the 10,000 files can be divided among several workers.

### Cloud Concepts Question 3

#### Classification

1. Gmail is SaaS because the user opens a finished application while Google manages the software and infrastructure.
2. Azure Virtual Machines are IaaS because Azure supplies virtual hardware while the developer manages the operating system and software.
3. AWS S3 is IaaS because it provides a basic storage resource that developers configure and use as part of their own systems.
4. GitHub Codespaces is PaaS because it provides a managed development environment where developers bring their repositories and code.
5. Snowflake is SaaS because customers use a complete managed data warehouse without maintaining its servers. It is also commonly described as a managed data platform.
6. Supabase is BaaS because it provides application backend features such as PostgreSQL, authentication, storage, and generated APIs.

#### Service models

IaaS provides basic resources such as virtual machines, networks, and storage. With Azure Virtual Machines, I would manage the operating system, security updates, runtime, and application.

PaaS provides a managed place to run code. With GitHub Codespaces, I manage my code and development configuration while the platform manages the underlying compute environment.

SaaS is a finished application delivered over the internet. With Gmail, I manage my account and data while Google manages the application, servers, updates, and availability.

### Cloud Concepts Question 4

A managed data platform such as Snowflake or Databricks combines cloud resources into a ready-to-use environment for analytics and data engineering. It is faster to start and requires less infrastructure work than building directly on AWS or GCP. In exchange, I give up some control and flexibility. I may also accept higher costs and greater dependence on the platform.

### Cloud Concepts Question 5

The cloud is probably unnecessary when the data fits comfortably on one computer and the work does not need large amounts of compute. Local processing can be cheaper and faster for an early prototype like that.

## Part 2: Cloud Landscape

### Cloud Landscape Question 1

1. AWS has the broadest service catalog and is a common choice for startups and large organizations that need many infrastructure options.
2. GCP is especially strong in analytics and machine learning. It fits organizations working with large datasets or ML systems.
3. Microsoft Azure integrates closely with Windows, Active Directory, and Microsoft 365. It is widely used by enterprises, government agencies, and organizations already invested in Microsoft products.

### Cloud Landscape Question 2

1. Access was easier because students can create their own Supabase accounts quickly while Azure often requires a tenant invitation and administrative setup.
2. Supabase was a better learning fit because relational tables and SQL transfer to many data jobs more directly than storing opaque files in Azure Blob Storage.
3. Supabase made the pipeline easier to understand because the raw and enriched stages can live in two related tables that are simple to inspect and debug.

This suggests that I should evaluate a cloud tool by more than its popularity. I should consider access, cost, the skills it teaches, and how naturally it fits the system I need to build.

### Cloud Landscape Question 3

1. Ten terabytes of images need object storage. Amazon S3 is one product that stores files by key and makes them available from other machines.
2. A four-hour GPU training job needs compute. An AWS EC2 GPU instance can run for the training period and then be stopped.
3. An API with changing traffic needs serverless compute. Google Cloud Run can add capacity during traffic spikes and scale down when demand falls.
4. Sending structured data to a language model needs an LLM API. OpenAI's API is one service that accepts structured input and returns generated text.

### Cloud Landscape Question 4

I would build a weather-running assistant that stores forecasts in Supabase, runs scheduled processing with Cloudflare Workers, and sends selected weather data to the OpenAI API for a short recommendation.

Using one provider could simplify billing, permissions, and monitoring. I would give up the ability to choose the simplest or strongest product for each part. It could also make the project more dependent on one vendor.
