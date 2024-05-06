https://blog.vllm.ai/2023/06/20/vllm.html

LLM은 모든 산업 분야에서 우리가 AI 를 사용하는 방법을 완전히 바꿀 것이다.
하지만 이런 모델을 서빙하는 것은 쉽지 않은 일이며, 비싼 하드웨어에서도 놀라울
정도로 느리다. vLLM은 LLM 추론을 빠르게 하기 위한 오픈소스 라이브러리이다.

vLLM은 **PagedAttention** 이라는 새로운 attention 알고리즘을 사용한다. 이
알고리즘은 attention key와 value를 효과적으로 관리한다.

HuggingFace Transformer에 비교해 24배의 성능을 낸다. 

HuggingFace Text Generation Inference (TGI) 보다 성능이 좋다 (3.5배 throughput)

## The Secret Sauce: PagedAttention

In vLLM, we identify that the performance of LLM serving is bottlenecked by
memory. In the autoregressive decoding process, all the input tokens to the LLM
produce their attention key and value tensors, and these tensors are kept in
GPU memory to generate next tokens. These cached key and value tensors are
often referred to as KV cache. The KV cache is

* *Large*: Takes up to 1.7GB for a single sequence in LLaMA-13B.
* *Dyanmic*: Its size depends on the sequence length, which is highly variable
  and unpredictable. As a result, efficiently managing the KV cache presents a
  significant challenge. We find that existing systems waste 60% - 80% of memory
  due to fragmentation and over-reservation.

To address this problem, we introduce **PagedAttention**, an attention
algorithm inspired by the classic idea of virtual memory and paging in
operating systems. Unlike the traditional attention algorithms, PagedAttention
allows storing continuous keys and values in non-contiguous memory space.
Specifically, PagedAttention partitions the KV cache of each sequence into
blocks, each block containing the keys and values for a fixed number of tokens.
During the attention computation, the PagedAttention kernel identifies and
fetches these blocks efficiently.

## Get started with vLLM

Install vLLM using `pip`:

First, create a new conda environment.
```
$ conda create -n myenv python=3.9 -y
$ conda activate myenv
```

Then, install vLLM with CUDA 12.1.

```
$ pip install vllm
```

만약 CUDA 11.8 과 함께 컴파일된 vLLM 바이너리를 설치하려면 다음과 같이 하면 된다.

```
# Install vLLM with CUDA 11.8.
export VLLM_VERSION=0.4.0
export PYTHON_VERSION=39
pip install https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu118-cp${PYTHON_VERSION}-cp${PYTHON_VERSION}-manylinux1_x86_64.whl --extra-index-url https://download.pytorch.org/whl/cu118
```

In order to be performant, vLLM has to compile many cuda kernels. The
compilation unfortunately introduces binary incompatibility with other CUDA
versions and PyTorch versions, even for the same PyTorch version with different
building configurations.

Therefore, it is recommended to install vLLM with a fresh new conda
environment. If either you have a different CUDA version or you want to use an
existing PyTorch installation, you need to build vLLM from source. See below
for instructions.

### Installation with ROCm

https://docs.vllm.ai/en/latest/getting_started/amd-installation.html

Docker image ([`Dockerfile.rocm`를 빌드하고, 그 안에서 vLLM 을 빌드하게 함. 일단 빌드를 할 수는 있겠지만, 훨씬 불편하지 않을까?

### Installation with Neuron

https://docs.vllm.ai/en/latest/getting_started/neuron-installation.html

> vLLM 0.3.3 onwards supports model inferencing and serving on AWS
> Trainium/Inferentia with Neuron SDK. At the moment Paged Attention is not
> supported in Neuron SDK, but naive continuous batching is supported in
> transformers-neuronx. Data types currently supported in Neuron SDK are FP16 and
> BF16.

PagedAttention은 Neuron SDK 에서 지원되지 않는다. 


