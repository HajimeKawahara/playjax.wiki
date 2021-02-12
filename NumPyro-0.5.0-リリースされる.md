https://github.com/pyro-ppl/numpyro/releases/tag/0.5.0

* NUTSでfoward微分が使用可能になった

Numpyro0.5.0はjax 0.2.8を使用する必要がある。GPU版のインストールは例えば（CUDA 10.1の場合）

`
pip install --upgrade jax==0.2.8 jaxlib==0.1.60+cuda101 -f https://storage.googleapis.com/jax-releases/jax_releases.html
`

とする。