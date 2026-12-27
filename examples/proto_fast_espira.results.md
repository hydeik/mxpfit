# Results of the prototype for issue #164

arm64 only, on top of 2f0664c. The outputs are unedited.

- `svd`: the full SVD, as on `master`. `fresh`: a new QR in every step, shared by both approximants.
- `upd+svd`, `upd+inv`: the updated QR with the SVD of `R`, or with inverse iteration on it. `+cache`: the Cauchy columns are kept.
- `upd` in single precision is `upd+svd+cache`. `wide1`: the selection in `f64`. `wide2`: the roots in `f64` as well.
- `excess`: `(|L w| - sigma_min) / (u sigma_max)`, the largest over the steps of a fit. `fb`: inverse iterations that fell back to the SVD.

## Time, double precision (`timing`)

```text
$1 / (1 + x)$|FastEsprit|0.013 ms|terms 5
$1 / (1 + x)$|svd|0.036 ms|build 0.003 factor 0.000 svd 0.014 eval 0.005 other 0.014|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|svd+cache|0.036 ms|build 0.003 factor 0.000 svd 0.014 eval 0.005 other 0.014|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|fresh|0.027 ms|build 0.002 factor 0.001 svd 0.006 eval 0.006 other 0.013|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|fresh+cache|0.027 ms|build 0.002 factor 0.001 svd 0.006 eval 0.004 other 0.013|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|upd+svd|0.029 ms|build 0.002 factor 0.003 svd 0.006 eval 0.005 other 0.013|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|upd+svd+cache|0.028 ms|build 0.002 factor 0.003 svd 0.006 eval 0.004 other 0.013|pts 6 res 5.6e-10 rebuild 0
$1 / (1 + x)$|upd+inv+cache|0.025 ms|build 0.002 factor 0.003 svd 0.002 eval 0.004 other 0.013|pts 6 res 5.6e-10 rebuild 0
$J_0(100 \pi x)$|FastEsprit|0.536 ms|terms 25
$J_0(100 \pi x)$|svd|4.826 ms|build 0.547 factor 0.000 svd 3.040 eval 0.511 other 0.728|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|svd+cache|4.554 ms|build 0.560 factor 0.000 svd 3.020 eval 0.233 other 0.742|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|fresh|2.379 ms|build 0.270 factor 0.504 svd 0.427 eval 0.500 other 0.678|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|fresh+cache|2.147 ms|build 0.290 factor 0.509 svd 0.423 eval 0.225 other 0.700|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|upd+svd|1.856 ms|build 0.043 factor 0.239 svd 0.420 eval 0.489 other 0.664|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|upd+svd+cache|1.662 ms|build 0.064 factor 0.244 svd 0.439 eval 0.222 other 0.693|pts 28 res 2.3e-10 rebuild 0
$J_0(100 \pi x)$|upd+inv+cache|1.271 ms|build 0.063 factor 0.243 svd 0.065 eval 0.219 other 0.681|pts 28 res 2.3e-10 rebuild 0
$\sin(x) / x$|FastEsprit|0.277 ms|terms 19
$\sin(x) / x$|svd|2.171 ms|build 0.280 factor 0.000 svd 1.232 eval 0.283 other 0.376|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|svd+cache|2.028 ms|build 0.287 factor 0.000 svd 1.193 eval 0.142 other 0.406|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|fresh|1.149 ms|build 0.137 factor 0.178 svd 0.164 eval 0.280 other 0.390|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|fresh+cache|1.025 ms|build 0.148 factor 0.177 svd 0.163 eval 0.138 other 0.398|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|upd+svd|0.972 ms|build 0.030 factor 0.121 svd 0.158 eval 0.277 other 0.386|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|upd+svd+cache|0.848 ms|build 0.043 factor 0.120 svd 0.159 eval 0.137 other 0.390|pts 20 res 4.1e-11 rebuild 0
$\sin(x) / x$|upd+inv+cache|0.720 ms|build 0.043 factor 0.120 svd 0.028 eval 0.137 other 0.392|pts 20 res 4.1e-11 rebuild 0
$x^2 e^{-x^2/2}$|FastEsprit|0.051 ms|terms 13
$x^2 e^{-x^2/2}$|svd|0.315 ms|build 0.035 factor 0.000 svd 0.166 eval 0.039 other 0.076|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|svd+cache|0.301 ms|build 0.037 factor 0.000 svd 0.165 eval 0.022 other 0.077|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|fresh|0.207 ms|build 0.017 factor 0.016 svd 0.057 eval 0.039 other 0.079|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|fresh+cache|0.189 ms|build 0.019 factor 0.015 svd 0.056 eval 0.021 other 0.077|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|upd+svd|0.199 ms|build 0.006 factor 0.019 svd 0.056 eval 0.039 other 0.079|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|upd+svd+cache|0.182 ms|build 0.009 factor 0.019 svd 0.056 eval 0.022 other 0.077|pts 14 res 5.5e-11 rebuild 0
$x^2 e^{-x^2/2}$|upd+inv+cache|0.141 ms|build 0.009 factor 0.019 svd 0.013 eval 0.022 other 0.079|pts 14 res 5.5e-11 rebuild 0
$H_0^{(1)}(1 + x)$|FastEsprit|0.372 ms|terms 14
$H_0^{(1)}(1 + x)$|svd|1.798 ms|build 0.156 factor 0.000 svd 1.134 eval 0.276 other 0.233|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|svd+cache|1.714 ms|build 0.178 factor 0.000 svd 1.135 eval 0.168 other 0.233|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|fresh|1.109 ms|build 0.147 factor 0.385 svd 0.067 eval 0.280 other 0.230|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|fresh+cache|1.025 ms|build 0.176 factor 0.384 svd 0.065 eval 0.169 other 0.230|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|upd+svd|0.784 ms|build 0.028 factor 0.181 svd 0.065 eval 0.277 other 0.232|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|upd+svd+cache|0.670 ms|build 0.046 factor 0.178 svd 0.065 eval 0.164 other 0.217|pts 14 res 8.7e-10 rebuild 0
$H_0^{(1)}(1 + x)$|upd+inv+cache|0.643 ms|build 0.047 factor 0.183 svd 0.014 eval 0.168 other 0.230|pts 14 res 8.7e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|FastEsprit|0.145 ms|terms 18
$e^{-(x - 4)^2/2 + 1.3 i x}$|svd|1.023 ms|build 0.068 factor 0.000 svd 0.697 eval 0.115 other 0.143|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|svd+cache|0.981 ms|build 0.075 factor 0.000 svd 0.704 eval 0.063 other 0.138|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|fresh|0.706 ms|build 0.062 factor 0.220 svd 0.165 eval 0.113 other 0.146|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|fresh+cache|0.652 ms|build 0.069 factor 0.219 svd 0.162 eval 0.061 other 0.141|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|upd+svd|0.510 ms|build 0.012 factor 0.096 svd 0.157 eval 0.110 other 0.135|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|upd+svd+cache|0.470 ms|build 0.018 factor 0.095 svd 0.157 eval 0.059 other 0.141|pts 19 res 1.9e-10 rebuild 0
$e^{-(x - 4)^2/2 + 1.3 i x}$|upd+inv+cache|0.342 ms|build 0.018 factor 0.095 svd 0.027 eval 0.059 other 0.143|pts 19 res 1.9e-10 rebuild 0
$\sin(101 \pi x) / (101 \sin(\pi x))$|FastEsprit|1.631 ms|terms 41
$\sin(101 \pi x) / (101 \sin(\pi x))$|svd|37.621 ms|build 3.470 factor 0.000 svd 28.060 eval 2.844 other 3.247|pts 52 res 9.3e-11 rebuild 0
$\sin(101 \pi x) / (101 \sin(\pi x))$|svd+cache|35.687 ms|build 3.538 factor 0.000 svd 27.898 eval 1.057 other 3.194|pts 52 res 9.3e-11 rebuild 0
$\sin(101 \pi x) / (101 \sin(\pi x))$|fresh|18.259 ms|build 1.882 factor 7.237 svd 2.680 eval 3.019 other 3.441|pts 54 res 3.0e-12 rebuild 0
$\sin(101 \pi x) / (101 \sin(\pi x))$|fresh+cache|16.439 ms|build 1.924 factor 7.242 svd 2.659 eval 1.136 other 3.478|pts 54 res 3.0e-12 rebuild 0
$\sin(101 \pi x) / (101 \sin(\pi x))$|upd+svd|12.140 ms|build 0.279 factor 2.741 svd 2.643 eval 3.002 other 3.474|pts 54 res 1.6e-13 rebuild 1
$\sin(101 \pi x) / (101 \sin(\pi x))$|upd+svd+cache|10.298 ms|build 0.341 factor 2.724 svd 2.641 eval 1.139 other 3.453|pts 54 res 1.9e-12 rebuild 1
$\sin(101 \pi x) / (101 \sin(\pi x))$|upd+inv+cache|9.229 ms|build 0.455 factor 3.786 svd 0.818 eval 1.059 other 3.111|pts 52 res 7.6e-13 rebuild 2
J0 N=4096|FastEsprit|1.658 ms|terms 25
J0 N=4096|svd|18.337 ms|build 2.162 factor 0.000 svd 11.721 eval 2.016 other 2.439|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|svd+cache|17.103 ms|build 2.237 factor 0.000 svd 11.668 eval 0.900 other 2.298|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|fresh|8.268 ms|build 1.088 factor 2.300 svd 0.451 eval 2.023 other 2.405|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|fresh+cache|7.216 ms|build 1.171 factor 2.276 svd 0.457 eval 0.902 other 2.409|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|upd+svd|5.934 ms|build 0.166 factor 0.881 svd 0.446 eval 2.024 other 2.417|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|upd+svd+cache|4.777 ms|build 0.242 factor 0.878 svd 0.420 eval 0.887 other 2.351|pts 28 res 5.2e-10 rebuild 0
J0 N=4096|upd+inv+cache|4.373 ms|build 0.239 factor 0.866 svd 0.068 eval 0.879 other 2.322|pts 28 res 5.2e-10 rebuild 0
J0 N=4096 c64|FastEsprit|3.639 ms|terms 26
J0 N=4096 c64|svd|34.973 ms|build 2.307 factor 0.000 svd 26.745 eval 3.464 other 2.457|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|svd+cache|33.408 ms|build 2.499 factor 0.000 svd 26.964 eval 1.620 other 2.324|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|fresh|19.793 ms|build 2.309 factor 11.058 svd 0.485 eval 3.482 other 2.458|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|fresh+cache|17.971 ms|build 2.474 factor 11.083 svd 0.488 eval 1.589 other 2.337|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|upd+svd|9.032 ms|build 0.204 factor 2.514 svd 0.478 eval 3.453 other 2.383|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|upd+svd+cache|7.275 ms|build 0.342 factor 2.483 svd 0.465 eval 1.573 other 2.413|pts 27 res 1.0e-9 rebuild 0
J0 N=4096 c64|upd+inv+cache|6.935 ms|build 0.343 factor 2.513 svd 0.050 eval 1.592 other 2.437|pts 27 res 1.0e-9 rebuild 0
noisy N=4096 M=60|FastEsprit|13.245 ms|terms 45
noisy N=4096 M=60|svd|114.645 ms|build 10.045 factor 0.000 svd 88.418 eval 7.810 other 8.372|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|svd+cache|109.981 ms|build 10.181 factor 0.000 svd 88.686 eval 3.069 other 8.045|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|fresh|48.815 ms|build 5.195 factor 22.801 svd 4.778 eval 7.768 other 8.273|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|fresh+cache|44.042 ms|build 5.369 factor 22.753 svd 4.722 eval 3.081 other 8.117|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|upd+svd|25.644 ms|build 0.389 factor 4.308 svd 4.812 eval 7.948 other 8.187|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|upd+svd+cache|20.755 ms|build 0.555 factor 4.312 svd 4.688 eval 3.062 other 8.138|pts 62 res 3.1e-3 rebuild 0
noisy N=4096 M=60|upd+inv+cache|21.203 ms|build 0.554 factor 4.235 svd 5.130 eval 3.045 other 8.238|pts 62 res 3.1e-3 rebuild 0
```

## Time, single precision (`t32`)

```text
$1 / (1 + x)$|N 120|FastEsprit 0.005|svd 0.020 (5 pts)|upd 0.016 (5 pts)|svd+wide1 0.016 (4 pts)|upd+wide1 0.013 (4 pts)|upd+wide2 0.013 (4 pts)
$J_0(100 \pi x)$|N 1030|FastEsprit 0.137|svd 0.937 (15 pts)|upd 0.287 (13 pts)|svd+wide1 0.800 (13 pts)|upd+wide1 0.349 (13 pts)|upd+wide2 0.343 (13 pts)
$\sin(x) / x$|N 1024|FastEsprit 0.092|svd 0.670 (13 pts)|upd 0.225 (11 pts)|svd+wide1 0.702 (12 pts)|upd+wide1 0.302 (12 pts)|upd+wide2 0.307 (12 pts)
$x^2 e^{-x^2/2}$|N 256|FastEsprit 0.020|svd 0.105 (9 pts)|upd 0.062 (9 pts)|svd+wide1 0.113 (8 pts)|upd+wide1 0.069 (8 pts)|upd+wide2 0.069 (8 pts)
$H_0^{(1)}(1 + x)$|N 1024|FastEsprit 0.088|svd 0.268 (6 pts)|upd 0.159 (6 pts)|svd+wide1 0.318 (6 pts)|upd+wide1 0.193 (6 pts)|upd+wide2 0.195 (6 pts)
$e^{-(x - 4)^2/2 + 1.3 i x}$|N 256|FastEsprit 0.043|svd 0.243 (11 pts)|upd 0.131 (11 pts)|svd+wide1 0.297 (11 pts)|upd+wide1 0.157 (11 pts)|upd+wide2 0.159 (11 pts)
$\sin(101 \pi x) / (101 \sin(\pi x))$|N 2000|FastEsprit 0.956|svd 7.716 (31 pts)|upd 1.640 (29 pts)|svd+wide1 11.074 (32 pts)|upd+wide1 2.399 (32 pts)|upd+wide2 2.483 (32 pts)
noisy M=60|N 4096|FastEsprit 13.745|svd 75.326 (62 pts)|upd 13.677 (62 pts)|svd+wide1 111.703 (62 pts)|upd+wide1 17.557 (62 pts)|upd+wide2 17.404 (62 pts)
```

## Accuracy (`accuracy`)

```text
$1 / (1 + x)$|120|f64|1e-6|svd|pts 4 terms 3|res 4.0e-6|appr 6.0e-7|excess 0.1|ratio-1 3e-10|sine 3e-8|rebuild 0/3|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-6|fresh|pts 4 terms 3|res 4.0e-6|appr 6.0e-7|excess 0.1|ratio-1 3e-10|sine 3e-8|rebuild 0/3|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-6|upd+svd|pts 4 terms 3|res 4.0e-6|appr 6.0e-7|excess 0.1|ratio-1 3e-10|sine 2e-8|rebuild 0/3|pivot 9.4e-2|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-6|upd+inv|pts 4 terms 3|res 4.0e-6|appr 6.0e-7|excess 0.1|ratio-1 3e-10|sine 2e-8|rebuild 0/3|pivot 9.4e-2|it 2.6 fb 0/5
$1 / (1 + x)$|120|f64|1e-10|svd|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 0/4|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-10|fresh|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 0/4|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-10|upd+svd|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-10|upd+inv|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 3e-8|rebuild 0/4|pivot 8.0e-2|it 2.7 fb 0/7
$1 / (1 + x)$|120|f64|1e-17|svd|pts 8 terms 7|res 4.1e-14|appr 2.3e-15|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-17|fresh|pts 8 terms 7|res 5.9e-14|appr 2.2e-15|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-17|upd+svd|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0 fb 0/0
$1 / (1 + x)$|120|f64|1e-17|upd+inv|pts 8 terms 7|res 5.8e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 3e-8|rebuild 0/5|pivot 7.5e-2|it 2.8 fb 0/9
$1 / (1 + x)$|120|f32|1e-3|svd|pts 3 terms 2|res 6.0e-4|appr 2.1e-4|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/2|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-3|fresh|pts 3 terms 2|res 2.4e-3|appr 2.1e-4|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/2|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-3|upd+svd|pts 3 terms 2|res 3.0e-3|appr 2.1e-4|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/2|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-3|upd+inv|pts 3 terms 2|res 3.3e-3|appr 2.1e-4|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/2|pivot 1.0e0|it 2.0 fb 0/3
$1 / (1 + x)$|120|f32|1e-9|svd|pts 5 terms 3|res 6.5e-5|appr 8.0e-6|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/3|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-9|fresh|pts 5 terms 4|res 9.4e-4|appr 2.9e-6|excess 0.3|ratio-1 -9e-8|sine 0e0|rebuild 0/3|pivot 1.0e0|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-9|upd+svd|pts 5 terms 3|res 2.8e-5|appr 7.3e-6|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/3|pivot 9.4e-2|it 0.0 fb 0/0
$1 / (1 + x)$|120|f32|1e-9|upd+inv|pts 5 terms 3|res 7.4e-6|appr 7.2e-7|excess 0.0|ratio-1 -9e-8|sine 0e0|rebuild 0/3|pivot 9.4e-2|it 2.8 fb 0/5
$J_0(100 \pi x)$|1030|f64|1e-6|svd|pts 18 terms 17|res 1.6e-6|appr 8.2e-7|excess 0.7|ratio-1 4e-10|sine 6e-8|rebuild 0/10|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-6|fresh|pts 18 terms 17|res 1.6e-6|appr 8.2e-7|excess 0.7|ratio-1 4e-10|sine 5e-8|rebuild 0/10|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-6|upd+svd|pts 18 terms 17|res 1.6e-6|appr 8.2e-7|excess 0.7|ratio-1 4e-10|sine 5e-8|rebuild 0/10|pivot 3.8e-1|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-6|upd+inv|pts 18 terms 17|res 1.6e-6|appr 8.2e-7|excess 33688.1|ratio-1 8e-10|sine 5e-6|rebuild 0/10|pivot 3.8e-1|it 4.8 fb 3/20
$J_0(100 \pi x)$|1030|f64|1e-10|svd|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 6e-8|rebuild 0/15|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-10|fresh|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-10|upd+svd|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-10|upd+inv|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 33688.1|ratio-1 1e-7|sine 5e-6|rebuild 0/15|pivot 3.5e-1|it 4.8 fb 3/30
$J_0(100 \pi x)$|1030|f64|1e-17|svd|pts 36 terms 34|res 2.1e-14|appr 4.1e-15|excess 0.7|ratio-1 1e-7|sine 6e-8|rebuild 0/19|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-17|fresh|pts 36 terms 34|res 2.0e-14|appr 5.4e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-17|upd+svd|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f64|1e-17|upd+inv|pts 34 terms 33|res 5.1e-14|appr 1.7e-14|excess 33688.1|ratio-1 1e-7|sine 6e-6|rebuild 0/18|pivot 3.3e-1|it 4.6 fb 3/36
$J_0(100 \pi x)$|1030|f32|1e-3|svd|pts 11 terms 10|res 1.0e-3|appr 8.7e-4|excess 0.7|ratio-1 9e-8|sine 0e0|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-3|fresh|pts 11 terms 10|res 8.9e-4|appr 5.0e-4|excess 1.4|ratio-1 2e-7|sine 0e0|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-3|upd+svd|pts 11 terms 9|res 3.8e-3|appr 9.7e-4|excess 0.7|ratio-1 9e-8|sine 0e0|rebuild 0/6|pivot 4.2e-1|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-3|upd+inv|pts 11 terms 10|res 1.0e-3|appr 5.3e-4|excess 0.7|ratio-1 9e-8|sine 3e-4|rebuild 0/6|pivot 4.2e-1|it 2.5 fb 1/12
$J_0(100 \pi x)$|1030|f32|1e-9|svd|pts 21 terms 18|res 4.1e-6|appr 5.8e-6|excess 0.7|ratio-1 9e-8|sine 0e0|rebuild 0/11|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-9|fresh|pts 23 terms 22|res 1.4e-6|appr 2.1e-7|excess 1.4|ratio-1 2e-7|sine 0e0|rebuild 0/12|pivot 1.0e0|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-9|upd+svd|pts 19 terms 19|res 3.0e-6|appr 3.5e-6|excess 1.4|ratio-1 9e-8|sine 0e0|rebuild 0/10|pivot 1.6e-1|it 0.0 fb 0/0
$J_0(100 \pi x)$|1030|f32|1e-9|upd+inv|pts 17 terms 15|res 8.1e-5|appr 9.2e-6|excess 0.7|ratio-1 9e-8|sine 3e-4|rebuild 0/9|pivot 4.1e-1|it 2.4 fb 1/18
$\sin(x) / x$|1024|f64|1e-6|svd|pts 16 terms 14|res 8.3e-7|appr 1.4e-7|excess 0.5|ratio-1 7e-10|sine 3e-8|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-6|fresh|pts 16 terms 14|res 8.3e-7|appr 1.4e-7|excess 0.9|ratio-1 7e-10|sine 3e-8|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-6|upd+svd|pts 16 terms 14|res 8.3e-7|appr 1.4e-7|excess 0.9|ratio-1 6e-10|sine 3e-8|rebuild 0/9|pivot 3.7e-1|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-6|upd+inv|pts 16 terms 14|res 8.3e-7|appr 1.4e-7|excess 110814.2|ratio-1 7e-10|sine 6e-6|rebuild 0/9|pivot 3.7e-1|it 4.8 fb 1/18
$\sin(x) / x$|1024|f64|1e-10|svd|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.5|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-10|fresh|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-10|upd+svd|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-10|upd+inv|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 110814.2|ratio-1 1e-7|sine 6e-6|rebuild 0/11|pivot 1.8e-1|it 4.6 fb 1/22
$\sin(x) / x$|1024|f64|1e-17|svd|pts 26 terms 24|res 4.0e-15|appr 1.6e-14|excess 0.8|ratio-1 1e-7|sine 3e-8|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-17|fresh|pts 26 terms 24|res 6.1e-15|appr 1.6e-14|excess 0.9|ratio-1 1e-7|sine 3e-6|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-17|upd+svd|pts 26 terms 24|res 6.6e-15|appr 6.9e-15|excess 1.2|ratio-1 1e-7|sine 2e-6|rebuild 2/14|pivot 9.2e-4|it 0.0 fb 0/0
$\sin(x) / x$|1024|f64|1e-17|upd+inv|pts 28 terms 27|res 6.2e-15|appr 1.6e-14|excess 110814.2|ratio-1 1e-7|sine 6e-6|rebuild 2/15|pivot 9.2e-4|it 4.4 fb 1/30
$\sin(x) / x$|1024|f32|1e-3|svd|pts 11 terms 9|res 4.4e-4|appr 2.2e-4|excess 0.5|ratio-1 1e-7|sine 7e-4|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-3|fresh|pts 10 terms 9|res 6.3e-4|appr 3.2e-4|excess 0.5|ratio-1 5e-7|sine 6e-4|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-3|upd+svd|pts 9 terms 8|res 2.8e-4|appr 5.7e-4|excess 0.5|ratio-1 3e-7|sine 6e-4|rebuild 0/5|pivot 6.3e-1|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-3|upd+inv|pts 10 terms 9|res 6.4e-4|appr 3.2e-4|excess 0.5|ratio-1 4e-7|sine 7e-4|rebuild 0/6|pivot 4.2e-1|it 4.4 fb 1/12
$\sin(x) / x$|1024|f32|1e-9|svd|pts 17 terms 16|res 2.5e-6|appr 5.8e-7|excess 0.5|ratio-1 1e-7|sine 7e-4|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-9|fresh|pts 12 terms 11|res 3.4e-5|appr 9.9e-6|excess 0.5|ratio-1 5e-7|sine 6e-4|rebuild 0/7|pivot 1.0e0|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-9|upd+svd|pts 13 terms 11|res 2.3e-5|appr 1.0e-5|excess 0.5|ratio-1 3e-7|sine 6e-4|rebuild 0/7|pivot 1.7e-1|it 0.0 fb 0/0
$\sin(x) / x$|1024|f32|1e-9|upd+inv|pts 12 terms 11|res 3.6e-5|appr 1.0e-5|excess 0.5|ratio-1 4e-7|sine 7e-4|rebuild 0/7|pivot 4.1e-1|it 4.3 fb 1/14
$x^2 e^{-x^2/2}$|256|f64|1e-6|svd|pts 10 terms 9|res 3.8e-7|appr 1.7e-7|excess 0.1|ratio-1 5e-13|sine 4e-8|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-6|fresh|pts 10 terms 9|res 3.8e-7|appr 1.7e-7|excess 0.1|ratio-1 3e-11|sine 3e-8|rebuild 0/6|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-6|upd+svd|pts 10 terms 9|res 3.8e-7|appr 1.7e-7|excess 0.2|ratio-1 3e-13|sine 0e0|rebuild 0/6|pivot 9.0e-1|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-6|upd+inv|pts 10 terms 9|res 3.8e-7|appr 1.7e-7|excess 18916.0|ratio-1 5e-11|sine 1e-6|rebuild 0/6|pivot 9.0e-1|it 3.7 fb 0/11
$x^2 e^{-x^2/2}$|256|f64|1e-10|svd|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.1|ratio-1 4e-7|sine 4e-8|rebuild 0/8|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-10|fresh|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.1|ratio-1 7e-8|sine 2e-7|rebuild 0/8|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-10|upd+svd|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-10|upd+inv|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 18916.0|ratio-1 6e-7|sine 1e-6|rebuild 0/8|pivot 7.0e-1|it 3.6 fb 0/15
$x^2 e^{-x^2/2}$|256|f64|1e-17|svd|pts 18 terms 17|res 4.1e-12|appr 8.4e-15|excess 0.3|ratio-1 4e-7|sine 4e-8|rebuild 0/10|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-17|fresh|pts 18 terms 17|res 1.0e-12|appr 6.7e-15|excess 0.1|ratio-1 7e-8|sine 2e-7|rebuild 0/10|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-17|upd+svd|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f64|1e-17|upd+inv|pts 18 terms 17|res 2.5e-12|appr 7.4e-15|excess 18916.0|ratio-1 6e-7|sine 1e-6|rebuild 0/10|pivot 6.9e-1|it 3.6 fb 0/19
$x^2 e^{-x^2/2}$|256|f32|1e-3|svd|pts 7 terms 6|res 1.2e-3|appr 1.7e-4|excess 0.5|ratio-1 5e-6|sine 5e-4|rebuild 0/4|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-3|fresh|pts 7 terms 6|res 1.2e-3|appr 1.7e-4|excess 0.6|ratio-1 6e-6|sine 3e-4|rebuild 0/4|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-3|upd+svd|pts 7 terms 6|res 1.2e-3|appr 1.6e-4|excess 0.5|ratio-1 7e-6|sine 3e-4|rebuild 0/4|pivot 9.0e-1|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-3|upd+inv|pts 7 terms 6|res 1.2e-3|appr 1.6e-4|excess 0.5|ratio-1 7e-6|sine 5e-4|rebuild 0/4|pivot 9.0e-1|it 3.3 fb 0/7
$x^2 e^{-x^2/2}$|256|f32|1e-9|svd|pts 9 terms 7|res 2.5e-5|appr 1.0e-5|excess 0.5|ratio-1 5e-6|sine 5e-4|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-9|fresh|pts 9 terms 7|res 2.3e-5|appr 1.0e-5|excess 0.6|ratio-1 6e-6|sine 3e-4|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-9|upd+svd|pts 9 terms 7|res 2.7e-5|appr 1.1e-5|excess 0.5|ratio-1 7e-6|sine 3e-4|rebuild 0/5|pivot 9.0e-1|it 0.0 fb 0/0
$x^2 e^{-x^2/2}$|256|f32|1e-9|upd+inv|pts 9 terms 7|res 2.4e-5|appr 1.0e-5|excess 0.5|ratio-1 7e-6|sine 5e-4|rebuild 0/5|pivot 9.0e-1|it 3.2 fb 0/9
$H_0^{(1)}(1 + x)$|1024|c64|1e-6|svd|pts 9 terms 8|res 2.0e-5|appr 3.5e-7|excess 0.0|ratio-1 4e-12|sine 3e-8|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-6|fresh|pts 9 terms 8|res 2.0e-5|appr 3.5e-7|excess 0.0|ratio-1 5e-12|sine 4e-8|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-6|upd+svd|pts 9 terms 8|res 2.0e-5|appr 3.5e-7|excess 0.0|ratio-1 7e-12|sine 3e-8|rebuild 0/9|pivot 3.5e-1|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-6|upd+inv|pts 9 terms 8|res 2.0e-5|appr 3.5e-7|excess 0.2|ratio-1 9e-12|sine 1e-7|rebuild 0/9|pivot 3.5e-1|it 3.7 fb 0/9
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|svd|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 4e-7|sine 3e-8|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|fresh|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 2e-7|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|upd+svd|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|upd+inv|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.2|ratio-1 4e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 3.6 fb 0/14
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|svd|pts 20 terms 19|res 4.0e-14|appr 2.4e-15|excess 0.0|ratio-1 4e-7|sine 3e-8|rebuild 0/20|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|fresh|pts 20 terms 19|res 5.0e-14|appr 1.3e-15|excess 0.0|ratio-1 3e-7|sine 2e-7|rebuild 0/20|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|upd+svd|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|upd+inv|pts 19 terms 18|res 2.1e-13|appr 4.7e-15|excess 0.2|ratio-1 4e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 3.6 fb 0/19
$H_0^{(1)}(1 + x)$|1024|c32|1e-3|svd|pts 5 terms 4|res 6.8e-3|appr 6.1e-4|excess 0.1|ratio-1 3e-6|sine 3e-4|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-3|fresh|pts 5 terms 4|res 6.8e-3|appr 6.1e-4|excess 0.1|ratio-1 5e-6|sine 3e-4|rebuild 0/5|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-3|upd+svd|pts 5 terms 4|res 6.8e-3|appr 6.1e-4|excess 0.0|ratio-1 5e-6|sine 0e0|rebuild 0/5|pivot 4.1e-1|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-3|upd+inv|pts 5 terms 4|res 6.8e-3|appr 6.1e-4|excess 0.1|ratio-1 3e-6|sine 3e-4|rebuild 0/5|pivot 4.1e-1|it 2.8 fb 0/5
$H_0^{(1)}(1 + x)$|1024|c32|1e-9|svd|pts 8 terms 7|res 7.2e-5|appr 2.9e-6|excess 0.1|ratio-1 3e-6|sine 3e-4|rebuild 0/8|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-9|fresh|pts 8 terms 7|res 7.3e-5|appr 2.8e-6|excess 0.1|ratio-1 5e-6|sine 3e-4|rebuild 0/8|pivot 1.0e0|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-9|upd+svd|pts 8 terms 7|res 6.3e-5|appr 2.9e-6|excess 0.0|ratio-1 5e-6|sine 0e0|rebuild 0/8|pivot 3.6e-1|it 0.0 fb 0/0
$H_0^{(1)}(1 + x)$|1024|c32|1e-9|upd+inv|pts 8 terms 7|res 7.6e-5|appr 2.9e-6|excess 0.1|ratio-1 3e-6|sine 3e-4|rebuild 0/8|pivot 3.6e-1|it 2.9 fb 0/8
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-6|svd|pts 14 terms 13|res 1.4e-6|appr 3.2e-7|excess 0.0|ratio-1 1e-15|sine 3e-8|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-6|fresh|pts 14 terms 13|res 1.4e-6|appr 3.2e-7|excess 0.0|ratio-1 4e-13|sine 3e-8|rebuild 0/14|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-6|upd+svd|pts 14 terms 13|res 1.4e-6|appr 3.2e-7|excess 0.0|ratio-1 7e-13|sine 4e-8|rebuild 0/14|pivot 4.8e-1|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-6|upd+inv|pts 14 terms 13|res 1.4e-6|appr 3.2e-7|excess 61152.5|ratio-1 3e-11|sine 4e-6|rebuild 0/14|pivot 4.8e-1|it 4.6 fb 0/14
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|svd|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 3e-8|rebuild 0/19|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|fresh|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 3e-8|rebuild 0/19|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|upd+svd|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|upd+inv|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 61152.5|ratio-1 5e-8|sine 4e-6|rebuild 0/19|pivot 3.2e-1|it 4.4 fb 0/19
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|svd|pts 23 terms 22|res 4.8e-13|appr 6.8e-15|excess 0.0|ratio-1 5e-8|sine 3e-8|rebuild 0/23|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|fresh|pts 23 terms 22|res 1.8e-13|appr 1.8e-14|excess 0.0|ratio-1 5e-8|sine 3e-8|rebuild 0/23|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|upd+svd|pts 24 terms 23|res 1.1e-13|appr 7.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 1/24|pivot 6.1e-3|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|upd+inv|pts 23 terms 22|res 2.6e-13|appr 3.1e-15|excess 61152.5|ratio-1 5e-8|sine 4e-6|rebuild 0/23|pivot 3.6e-2|it 4.2 fb 0/23
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-3|svd|pts 9 terms 8|res 6.3e-3|appr 9.4e-4|excess 0.2|ratio-1 2e-6|sine 0e0|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-3|fresh|pts 9 terms 8|res 6.3e-3|appr 9.4e-4|excess 0.1|ratio-1 2e-6|sine 3e-4|rebuild 0/9|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-3|upd+svd|pts 9 terms 8|res 6.4e-3|appr 9.4e-4|excess 0.1|ratio-1 3e-6|sine 5e-4|rebuild 0/9|pivot 4.9e-1|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-3|upd+inv|pts 9 terms 8|res 6.3e-3|appr 9.4e-4|excess 0.1|ratio-1 2e-6|sine 3e-4|rebuild 0/9|pivot 4.9e-1|it 4.1 fb 0/9
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-9|svd|pts 12 terms 11|res 2.3e-5|appr 8.6e-6|excess 0.2|ratio-1 2e-6|sine 0e0|rebuild 0/12|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-9|fresh|pts 12 terms 11|res 2.6e-5|appr 8.6e-6|excess 0.1|ratio-1 2e-6|sine 3e-4|rebuild 0/12|pivot 1.0e0|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-9|upd+svd|pts 12 terms 11|res 2.3e-5|appr 8.6e-6|excess 0.1|ratio-1 3e-6|sine 5e-4|rebuild 0/12|pivot 4.8e-1|it 0.0 fb 0/0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c32|1e-9|upd+inv|pts 12 terms 11|res 2.8e-5|appr 8.6e-6|excess 0.1|ratio-1 2e-6|sine 3e-4|rebuild 0/12|pivot 4.8e-1|it 4.0 fb 0/12
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-6|svd|pts 44 terms 42|res 8.0e-7|appr 4.1e-7|excess 0.1|ratio-1 2e-7|sine 4e-8|rebuild 0/22|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-6|fresh|pts 44 terms 42|res 8.1e-7|appr 4.1e-7|excess 0.1|ratio-1 5e-7|sine 3e-8|rebuild 0/22|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-6|upd+svd|pts 44 terms 42|res 8.1e-7|appr 4.1e-7|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 0/22|pivot 2.6e-1|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-6|upd+inv|pts 46 terms 45|res 4.1e-9|appr 1.0e-7|excess 145.4|ratio-1 2e-7|sine 9e-6|rebuild 1/23|pivot 2.3e-3|it 4.8 fb 8/46
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|svd|pts 52 terms 50|res 9.3e-11|appr 8.2e-12|excess 0.1|ratio-1 2e-7|sine 4e-8|rebuild 0/26|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|fresh|pts 54 terms 52|res 3.0e-12|appr 4.8e-11|excess 0.1|ratio-1 5e-7|sine 3e-8|rebuild 0/27|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|upd+svd|pts 54 terms 53|res 1.6e-13|appr 6.2e-12|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot 4.0e-3|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|upd+inv|pts 52 terms 50|res 7.6e-13|appr 1.1e-11|excess 145.4|ratio-1 2e-7|sine 9e-6|rebuild 2/26|pivot 2.3e-3|it 4.8 fb 10/52
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|svd|pts 60 terms 59|res 1.1e-13|appr 1.7e-14|excess 0.1|ratio-1 2e-7|sine 4e-8|rebuild 0/30|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|fresh|pts 62 terms 60|res 5.7e-13|appr 5.8e-13|excess 0.1|ratio-1 5e-7|sine 3e-8|rebuild 0/31|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|upd+svd|pts 62 terms 60|res 4.2e-13|appr 2.4e-14|excess 0.8|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot 4.0e-3|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|upd+inv|pts 62 terms 59|res 3.7e-12|appr 2.1e-14|excess 145.4|ratio-1 2e-7|sine 9e-6|rebuild 2/31|pivot 2.3e-3|it 5.1 fb 12/61
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-3|svd|pts 25 terms 20|res 2.8e-1|appr 8.1e-4|excess 0.7|ratio-1 1e-5|sine 3e-4|rebuild 0/13|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-3|fresh|pts 23 terms 18|res 3.7e-1|appr 6.0e-4|excess 0.7|ratio-1 5e-6|sine 3e-4|rebuild 0/12|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-3|upd+svd|pts 23 terms 18|res 3.5e-1|appr 2.6e-4|excess 0.7|ratio-1 6e-6|sine 5e-4|rebuild 0/12|pivot 1.7e-1|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-3|upd+inv|pts 23 terms 18|res 3.5e-1|appr 2.7e-4|excess 0.7|ratio-1 1e-5|sine 5e-4|rebuild 0/12|pivot 1.7e-1|it 4.8 fb 5/24
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-9|svd|pts 35 terms 29|res 1.7e-1|appr 6.6e-6|excess 0.7|ratio-1 1e-5|sine 3e-4|rebuild 0/18|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-9|fresh|pts 29 terms 21|res 4.3e-1|appr 1.1e-5|excess 0.7|ratio-1 5e-6|sine 3e-4|rebuild 0/15|pivot 1.0e0|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-9|upd+svd|pts 29 terms 22|res 2.7e-1|appr 1.1e-5|excess 0.7|ratio-1 6e-6|sine 5e-4|rebuild 0/15|pivot 1.4e-1|it 0.0 fb 0/0
$\sin(101 \pi x) / (101 \sin|2000|f32|1e-9|upd+inv|pts 29 terms 22|res 2.7e-1|appr 1.1e-5|excess 0.7|ratio-1 1e-5|sine 5e-4|rebuild 0/15|pivot 1.4e-1|it 4.5 fb 5/30
```

## Noise (`noise`)

```text
four pairs|1e-2|I|svd|terms 8|res 3.27e-3|root err 7.0e-6|excess 2.1|rebuild 0/104
four pairs|1e-2|I|fresh|terms 8|res 3.27e-3|root err 7.0e-6|excess 1.6|rebuild 0/104
four pairs|1e-2|I|upd+svd|terms 8|res 3.27e-3|root err 7.0e-6|excess 2.1|rebuild 0/104
four pairs|1e-2|I|upd+inv|terms 8|res 3.27e-3|root err 7.0e-6|excess 284383.6|rebuild 0/104
four pairs|1e-2|II|svd|terms 8|res 3.17e-3|root err 5.3e-6|excess 2.1|rebuild 0/104
four pairs|1e-2|II|fresh|terms 8|res 3.17e-3|root err 5.3e-6|excess 1.6|rebuild 0/104
four pairs|1e-2|II|upd+svd|terms 8|res 3.17e-3|root err 5.3e-6|excess 2.1|rebuild 0/104
four pairs|1e-2|II|upd+inv|terms 8|res 3.17e-3|root err 5.3e-6|excess 284383.6|rebuild 0/104
four pairs|1e-5|I|svd|terms 40|res 3.33e-3|root err 7.2e-6|excess 2.1|rebuild 0/422
four pairs|1e-5|I|fresh|terms 40|res 3.33e-3|root err 7.2e-6|excess 1.6|rebuild 0/422
four pairs|1e-5|I|upd+svd|terms 40|res 3.33e-3|root err 7.2e-6|excess 2.1|rebuild 0/422
four pairs|1e-5|I|upd+inv|terms 40|res 3.33e-3|root err 7.2e-6|excess 284383.6|rebuild 0/422
four pairs|1e-5|II|svd|terms 41|res 3.19e-3|root err 5.0e-6|excess 2.1|rebuild 0/422
four pairs|1e-5|II|fresh|terms 41|res 3.19e-3|root err 5.0e-6|excess 1.6|rebuild 0/422
four pairs|1e-5|II|upd+svd|terms 41|res 3.19e-3|root err 5.0e-6|excess 2.1|rebuild 0/422
four pairs|1e-5|II|upd+inv|terms 41|res 3.19e-3|root err 5.0e-6|excess 284383.6|rebuild 0/422
one real, two pairs|1e-2|I|svd|terms 5|res 9.50e-3|root err 2.7e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|I|fresh|terms 5|res 9.50e-3|root err 2.7e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|I|upd+svd|terms 5|res 9.50e-3|root err 2.7e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|I|upd+inv|terms 5|res 9.50e-3|root err 2.7e-3|excess 24.5|rebuild 0/60
one real, two pairs|1e-2|II|svd|terms 5|res 7.96e-3|root err 1.9e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|II|fresh|terms 5|res 7.96e-3|root err 1.9e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|II|upd+svd|terms 5|res 7.96e-3|root err 1.9e-3|excess 2.2|rebuild 0/60
one real, two pairs|1e-2|II|upd+inv|terms 5|res 7.96e-3|root err 1.9e-3|excess 24.5|rebuild 0/60
one real, two pairs|1e-5|I|svd|terms 40|res 3.53e-3|root err 6.6e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|I|fresh|terms 40|res 3.53e-3|root err 6.6e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|I|upd+svd|terms 40|res 3.53e-3|root err 6.6e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|I|upd+inv|terms 40|res 3.53e-3|root err 5.8e-4|excess 1028870279.5|rebuild 0/421
one real, two pairs|1e-5|II|svd|terms 40|res 3.24e-3|root err 1.9e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|II|fresh|terms 40|res 3.24e-3|root err 1.9e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|II|upd+svd|terms 40|res 3.24e-3|root err 1.9e-4|excess 2.2|rebuild 0/421
one real, two pairs|1e-5|II|upd+inv|terms 40|res 3.24e-3|root err 1.9e-4|excess 1028870279.5|rebuild 0/421
```

## Samples moved by one unit in the last place (`perturb`)

```text
$1 / (1 + x)$|1e-10|svd|terms 5..5 med 5|res 5.6e-10..5.6e-10 med 5.6e-10
$1 / (1 + x)$|1e-10|fresh|terms 5..5 med 5|res 5.6e-10..5.6e-10 med 5.6e-10
$1 / (1 + x)$|1e-10|upd+svd|terms 5..5 med 5|res 5.6e-10..5.6e-10 med 5.6e-10
$1 / (1 + x)$|1e-10|upd+inv|terms 5..5 med 5|res 5.6e-10..5.6e-10 med 5.6e-10
$1 / (1 + x)$|1e-17|svd|terms 7..7 med 7|res 4.4e-14..6.7e-14 med 5.3e-14
$1 / (1 + x)$|1e-17|fresh|terms 7..7 med 7|res 4.0e-14..7.1e-14 med 5.3e-14
$1 / (1 + x)$|1e-17|upd+svd|terms 7..7 med 7|res 3.7e-14..6.0e-14 med 5.2e-14
$1 / (1 + x)$|1e-17|upd+inv|terms 7..7 med 7|res 4.3e-14..6.2e-14 med 5.1e-14
$J_0(100 \pi x)$|1e-10|svd|terms 27..27 med 27|res 2.3e-10..2.3e-10 med 2.3e-10
$J_0(100 \pi x)$|1e-10|fresh|terms 27..27 med 27|res 2.3e-10..2.3e-10 med 2.3e-10
$J_0(100 \pi x)$|1e-10|upd+svd|terms 27..27 med 27|res 2.3e-10..2.3e-10 med 2.3e-10
$J_0(100 \pi x)$|1e-10|upd+inv|terms 27..27 med 27|res 2.3e-10..2.3e-10 med 2.3e-10
$J_0(100 \pi x)$|1e-17|svd|terms 34..36 med 34|res 1.9e-14..8.3e-14 med 2.6e-14
$J_0(100 \pi x)$|1e-17|fresh|terms 33..36 med 34|res 1.7e-14..6.8e-14 med 2.6e-14
$J_0(100 \pi x)$|1e-17|upd+svd|terms 33..36 med 34|res 1.4e-14..7.7e-14 med 2.4e-14
$J_0(100 \pi x)$|1e-17|upd+inv|terms 33..33 med 33|res 1.4e-14..7.6e-14 med 2.3e-14
$\sin(x) / x$|1e-10|svd|terms 19..19 med 19|res 4.1e-11..4.1e-11 med 4.1e-11
$\sin(x) / x$|1e-10|fresh|terms 19..19 med 19|res 4.1e-11..4.1e-11 med 4.1e-11
$\sin(x) / x$|1e-10|upd+svd|terms 19..19 med 19|res 4.1e-11..4.1e-11 med 4.1e-11
$\sin(x) / x$|1e-10|upd+inv|terms 19..19 med 19|res 4.1e-11..4.1e-11 med 4.1e-11
$\sin(x) / x$|1e-17|svd|terms 23..28 med 24|res 1.6e-15..6.2e-14 med 7.1e-15
$\sin(x) / x$|1e-17|fresh|terms 23..30 med 24|res 2.1e-15..1.8e-13 med 8.0e-15
$\sin(x) / x$|1e-17|upd+svd|terms 23..28 med 24|res 1.9e-15..2.4e-14 med 6.4e-15
$\sin(x) / x$|1e-17|upd+inv|terms 23..27 med 24|res 2.1e-15..1.0e-13 med 1.6e-14
$x^2 e^{-x^2/2}$|1e-10|svd|terms 13..13 med 13|res 5.5e-11..5.5e-11 med 5.5e-11
$x^2 e^{-x^2/2}$|1e-10|fresh|terms 13..13 med 13|res 5.5e-11..5.5e-11 med 5.5e-11
$x^2 e^{-x^2/2}$|1e-10|upd+svd|terms 13..13 med 13|res 5.5e-11..5.5e-11 med 5.5e-11
$x^2 e^{-x^2/2}$|1e-10|upd+inv|terms 13..13 med 13|res 5.5e-11..5.5e-11 med 5.5e-11
$x^2 e^{-x^2/2}$|1e-17|svd|terms 17..17 med 17|res 9.3e-13..4.8e-12 med 1.9e-12
$x^2 e^{-x^2/2}$|1e-17|fresh|terms 17..17 med 17|res 8.7e-13..3.9e-12 med 2.2e-12
$x^2 e^{-x^2/2}$|1e-17|upd+svd|terms 17..17 med 17|res 9.2e-13..4.2e-12 med 2.8e-12
$x^2 e^{-x^2/2}$|1e-17|upd+inv|terms 17..17 med 17|res 9.8e-13..5.0e-12 med 2.6e-12
$H_0^{(1)}(1 + x)$|1e-10|svd|terms 13..13 med 13|res 8.7e-10..8.7e-10 med 8.7e-10
$H_0^{(1)}(1 + x)$|1e-10|fresh|terms 13..13 med 13|res 8.7e-10..8.7e-10 med 8.7e-10
$H_0^{(1)}(1 + x)$|1e-10|upd+svd|terms 13..13 med 13|res 8.7e-10..8.7e-10 med 8.7e-10
$H_0^{(1)}(1 + x)$|1e-10|upd+inv|terms 13..13 med 13|res 8.7e-10..8.7e-10 med 8.7e-10
$H_0^{(1)}(1 + x)$|1e-17|svd|terms 18..19 med 19|res 3.3e-14..3.5e-13 med 1.3e-13
$H_0^{(1)}(1 + x)$|1e-17|fresh|terms 18..19 med 19|res 3.7e-14..3.5e-13 med 5.4e-14
$H_0^{(1)}(1 + x)$|1e-17|upd+svd|terms 18..19 med 18|res 4.1e-14..2.8e-13 med 1.8e-13
$H_0^{(1)}(1 + x)$|1e-17|upd+inv|terms 18..18 med 18|res 1.3e-13..2.6e-13 med 1.8e-13
$e^{-(x - 4)^2/2 + 1.3 i|1e-10|svd|terms 18..18 med 18|res 1.9e-10..1.9e-10 med 1.9e-10
$e^{-(x - 4)^2/2 + 1.3 i|1e-10|fresh|terms 18..18 med 18|res 1.9e-10..1.9e-10 med 1.9e-10
$e^{-(x - 4)^2/2 + 1.3 i|1e-10|upd+svd|terms 18..18 med 18|res 1.9e-10..1.9e-10 med 1.9e-10
$e^{-(x - 4)^2/2 + 1.3 i|1e-10|upd+inv|terms 18..18 med 18|res 1.9e-10..1.9e-10 med 1.9e-10
$e^{-(x - 4)^2/2 + 1.3 i|1e-17|svd|terms 22..22 med 22|res 1.0e-13..3.0e-13 med 2.1e-13
$e^{-(x - 4)^2/2 + 1.3 i|1e-17|fresh|terms 22..23 med 22|res 9.1e-14..5.0e-13 med 2.2e-13
$e^{-(x - 4)^2/2 + 1.3 i|1e-17|upd+svd|terms 22..22 med 22|res 9.6e-14..5.9e-13 med 1.9e-13
$e^{-(x - 4)^2/2 + 1.3 i|1e-17|upd+inv|terms 21..22 med 22|res 6.7e-14..1.5e-12 med 2.1e-13
$\sin(101 \pi x) / (101 |1e-10|svd|terms 50..53 med 51|res 1.3e-13..1.1e-10 med 1.5e-12
$\sin(101 \pi x) / (101 |1e-10|fresh|terms 50..52 med 52|res 1.6e-12..1.2e-10 med 3.2e-12
$\sin(101 \pi x) / (101 |1e-10|upd+svd|terms 50..53 med 52|res 1.6e-13..1.1e-10 med 1.6e-12
$\sin(101 \pi x) / (101 |1e-10|upd+inv|terms 48..52 med 50|res 3.0e-13..2.3e-10 med 1.4e-12
$\sin(101 \pi x) / (101 |1e-17|svd|terms 56..61 med 61|res 4.6e-14..5.1e-12 med 5.0e-13
$\sin(101 \pi x) / (101 |1e-17|fresh|terms 57..62 med 61|res 1.4e-13..6.0e-13 med 4.6e-13
$\sin(101 \pi x) / (101 |1e-17|upd+svd|terms 56..61 med 60|res 5.9e-14..1.4e-12 med 5.0e-13
$\sin(101 \pi x) / (101 |1e-17|upd+inv|terms 55..62 med 58|res 7.7e-14..2.3e-11 med 4.4e-13
```

## The same in single precision (`p32`)

```text
$1 / (1 + x)$|I|1e-2|svd|pts 3..4 med 3|terms med 2|res/eps med 0.20 p90 0.41 max 0.76
$1 / (1 + x)$|I|1e-2|upd|pts 3..4 med 3|terms med 2|res/eps med 0.21 p90 0.40 max 0.73
$1 / (1 + x)$|I|1e-2|svd+wide1|pts 3..4 med 4|terms med 2|res/eps med 0.07 p90 0.22 max 0.40
$1 / (1 + x)$|I|1e-2|upd+wide1|pts 3..4 med 4|terms med 2|res/eps med 0.07 p90 0.22 max 0.40
$1 / (1 + x)$|I|1e-2|upd+wide2|pts 3..4 med 4|terms med 2|res/eps med 0.07 p90 0.07 max 0.07
$1 / (1 + x)$|I|1e-3|svd|pts 3..4 med 3|terms med 2|res/eps med 2.01 p90 4.07 max 7.58
$1 / (1 + x)$|I|1e-3|upd|pts 3..4 med 3|terms med 2|res/eps med 2.14 p90 3.98 max 7.30
$1 / (1 + x)$|I|1e-3|svd+wide1|pts 3..4 med 4|terms med 2|res/eps med 0.72 p90 2.21 max 3.97
$1 / (1 + x)$|I|1e-3|upd+wide1|pts 3..4 med 4|terms med 2|res/eps med 0.72 p90 2.21 max 3.97
$1 / (1 + x)$|I|1e-3|upd+wide2|pts 3..4 med 4|terms med 2|res/eps med 0.72 p90 0.72 max 0.72
$1 / (1 + x)$|I|1e-4|svd|pts 4..5 med 5|terms med 3|res/eps med 0.75 p90 1.26 max 7.22
$1 / (1 + x)$|I|1e-4|upd|pts 4..5 med 5|terms med 3|res/eps med 0.34 p90 0.98 max 7.21
$1 / (1 + x)$|I|1e-4|svd+wide1|pts 4..5 med 4|terms med 2|res/eps med 7.21 p90 7.23 max 7.26
$1 / (1 + x)$|I|1e-4|upd+wide1|pts 4..5 med 4|terms med 2|res/eps med 7.21 p90 7.23 max 7.26
$1 / (1 + x)$|I|1e-4|upd+wide2|pts 4..5 med 4|terms med 2|res/eps med 7.21 p90 7.21 max 7.21
$1 / (1 + x)$|I|1e-5|svd|pts 4..7 med 7|terms med 5|res/eps med 0.58 p90 8.12 max 123.48
$1 / (1 + x)$|I|1e-5|upd|pts 4..5 med 5|terms med 3|res/eps med 2.86 p90 45.43 max 101.32
$1 / (1 + x)$|I|1e-5|svd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.52 p90 0.86 max 1.19
$1 / (1 + x)$|I|1e-5|upd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.52 p90 0.86 max 1.19
$1 / (1 + x)$|I|1e-5|upd+wide2|pts 4..5 med 4|terms med 3|res/eps med 0.34 p90 0.40 max 0.63
$1 / (1 + x)$|II|1e-2|svd|pts 3..4 med 3|terms med 2|res/eps med 0.03 p90 0.04 max 0.05
$1 / (1 + x)$|II|1e-2|upd|pts 3..4 med 3|terms med 2|res/eps med 0.03 p90 0.04 max 0.05
$1 / (1 + x)$|II|1e-2|svd+wide1|pts 3..4 med 4|terms med 3|res/eps med 0.00 p90 0.03 max 0.05
$1 / (1 + x)$|II|1e-2|upd+wide1|pts 3..4 med 4|terms med 3|res/eps med 0.00 p90 0.03 max 0.05
$1 / (1 + x)$|II|1e-2|upd+wide2|pts 3..4 med 4|terms med 3|res/eps med 0.00 p90 0.03 max 0.03
$1 / (1 + x)$|II|1e-3|svd|pts 3..4 med 3|terms med 2|res/eps med 0.32 p90 0.37 max 0.45
$1 / (1 + x)$|II|1e-3|upd|pts 3..4 med 3|terms med 2|res/eps med 0.32 p90 0.37 max 0.45
$1 / (1 + x)$|II|1e-3|svd+wide1|pts 3..4 med 4|terms med 3|res/eps med 0.01 p90 0.32 max 0.45
$1 / (1 + x)$|II|1e-3|upd+wide1|pts 3..4 med 4|terms med 3|res/eps med 0.01 p90 0.32 max 0.45
$1 / (1 + x)$|II|1e-3|upd+wide2|pts 3..4 med 4|terms med 3|res/eps med 0.00 p90 0.32 max 0.33
$1 / (1 + x)$|II|1e-4|svd|pts 4..5 med 5|terms med 3|res/eps med 0.09 p90 0.17 max 0.26
$1 / (1 + x)$|II|1e-4|upd|pts 4..5 med 5|terms med 3|res/eps med 0.09 p90 0.17 max 0.26
$1 / (1 + x)$|II|1e-4|svd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.11 p90 0.18 max 0.25
$1 / (1 + x)$|II|1e-4|upd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.11 p90 0.18 max 0.25
$1 / (1 + x)$|II|1e-4|upd+wide2|pts 4..5 med 4|terms med 3|res/eps med 0.04 p90 0.05 max 0.05
$1 / (1 + x)$|II|1e-5|svd|pts 4..7 med 7|terms med 3|res/eps med 1.46 p90 4.58 max 6.36
$1 / (1 + x)$|II|1e-5|upd|pts 4..5 med 5|terms med 3|res/eps med 0.72 p90 1.44 max 2.13
$1 / (1 + x)$|II|1e-5|svd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.91 p90 1.53 max 2.10
$1 / (1 + x)$|II|1e-5|upd+wide1|pts 4..5 med 4|terms med 3|res/eps med 0.91 p90 1.53 max 2.10
$1 / (1 + x)$|II|1e-5|upd+wide2|pts 4..5 med 4|terms med 3|res/eps med 0.37 p90 0.41 max 0.43
$J_0(100 \pi x)$|I|1e-2|svd|pts 8..9 med 9|terms med 7|res/eps med 1.69 p90 3.32 max 3.38
$J_0(100 \pi x)$|I|1e-2|upd|pts 9..9 med 9|terms med 7|res/eps med 1.69 p90 1.74 max 7.81
$J_0(100 \pi x)$|I|1e-2|svd+wide1|pts 9..9 med 9|terms med 7|res/eps med 7.81 p90 7.81 max 7.81
$J_0(100 \pi x)$|I|1e-2|upd+wide1|pts 9..9 med 9|terms med 7|res/eps med 7.81 p90 7.81 max 7.81
$J_0(100 \pi x)$|I|1e-2|upd+wide2|pts 9..9 med 9|terms med 7|res/eps med 7.81 p90 7.81 max 7.81
$J_0(100 \pi x)$|I|1e-3|svd|pts 11..14 med 11|terms med 10|res/eps med 0.83 p90 3.72 max 3.90
$J_0(100 \pi x)$|I|1e-3|upd|pts 11..11 med 11|terms med 10|res/eps med 0.92 p90 1.58 max 3.98
$J_0(100 \pi x)$|I|1e-3|svd+wide1|pts 11..11 med 11|terms med 10|res/eps med 1.58 p90 1.58 max 1.58
$J_0(100 \pi x)$|I|1e-3|upd+wide1|pts 11..11 med 11|terms med 10|res/eps med 1.58 p90 1.58 max 1.58
$J_0(100 \pi x)$|I|1e-3|upd+wide2|pts 11..11 med 11|terms med 10|res/eps med 1.58 p90 1.58 max 1.58
$J_0(100 \pi x)$|I|1e-4|svd|pts 13..19 med 17|terms med 14|res/eps med 0.85 p90 1.90 max 2.45
$J_0(100 \pi x)$|I|1e-4|upd|pts 13..21 med 15|terms med 13|res/eps med 1.76 p90 3.35 max 5.54
$J_0(100 \pi x)$|I|1e-4|svd+wide1|pts 13..13 med 13|terms med 12|res/eps med 5.52 p90 5.53 max 5.55
$J_0(100 \pi x)$|I|1e-4|upd+wide1|pts 13..13 med 13|terms med 12|res/eps med 5.52 p90 5.53 max 5.55
$J_0(100 \pi x)$|I|1e-4|upd+wide2|pts 13..13 med 13|terms med 12|res/eps med 5.52 p90 5.52 max 5.53
$J_0(100 \pi x)$|I|1e-5|svd|pts 17..23 med 21|terms med 19|res/eps med 0.53 p90 1.44 max 5.28
$J_0(100 \pi x)$|I|1e-5|upd|pts 16..27 med 21|terms med 20|res/eps med 0.34 p90 1.23 max 3.46
$J_0(100 \pi x)$|I|1e-5|svd+wide1|pts 16..16 med 16|terms med 15|res/eps med 0.57 p90 0.72 max 0.95
$J_0(100 \pi x)$|I|1e-5|upd+wide1|pts 16..16 med 16|terms med 15|res/eps med 0.57 p90 0.72 max 0.95
$J_0(100 \pi x)$|I|1e-5|upd+wide2|pts 16..16 med 16|terms med 15|res/eps med 0.57 p90 0.62 max 0.68
$J_0(100 \pi x)$|II|1e-2|svd|pts 8..9 med 9|terms med 8|res/eps med 0.59 p90 3.09 max 3.09
$J_0(100 \pi x)$|II|1e-2|upd|pts 9..9 med 9|terms med 8|res/eps med 0.59 p90 0.59 max 1.49
$J_0(100 \pi x)$|II|1e-2|svd+wide1|pts 9..9 med 9|terms med 8|res/eps med 1.49 p90 1.49 max 1.49
$J_0(100 \pi x)$|II|1e-2|upd+wide1|pts 9..9 med 9|terms med 8|res/eps med 1.49 p90 1.49 max 1.49
$J_0(100 \pi x)$|II|1e-2|upd+wide2|pts 9..9 med 9|terms med 8|res/eps med 1.49 p90 1.49 max 1.49
$J_0(100 \pi x)$|II|1e-3|svd|pts 11..14 med 11|terms med 10|res/eps med 0.83 p90 0.90 max 1.03
$J_0(100 \pi x)$|II|1e-3|upd|pts 11..11 med 11|terms med 10|res/eps med 0.84 p90 0.87 max 2.20
$J_0(100 \pi x)$|II|1e-3|svd+wide1|pts 11..11 med 11|terms med 10|res/eps med 2.20 p90 2.20 max 2.20
$J_0(100 \pi x)$|II|1e-3|upd+wide1|pts 11..11 med 11|terms med 10|res/eps med 2.20 p90 2.20 max 2.20
$J_0(100 \pi x)$|II|1e-3|upd+wide2|pts 11..11 med 11|terms med 10|res/eps med 2.20 p90 2.20 max 2.20
$J_0(100 \pi x)$|II|1e-4|svd|pts 13..19 med 17|terms med 14|res/eps med 0.35 p90 0.74 max 2.05
$J_0(100 \pi x)$|II|1e-4|upd|pts 13..21 med 15|terms med 14|res/eps med 0.45 p90 2.00 max 8.55
$J_0(100 \pi x)$|II|1e-4|svd+wide1|pts 13..13 med 13|terms med 12|res/eps med 8.53 p90 8.54 max 8.56
$J_0(100 \pi x)$|II|1e-4|upd+wide1|pts 13..13 med 13|terms med 12|res/eps med 8.53 p90 8.54 max 8.56
$J_0(100 \pi x)$|II|1e-4|upd+wide2|pts 13..13 med 13|terms med 12|res/eps med 8.51 p90 8.52 max 8.52
$J_0(100 \pi x)$|II|1e-5|svd|pts 17..23 med 21|terms med 14|res/eps med 2.56 p90 4.72 max 6.79
$J_0(100 \pi x)$|II|1e-5|upd|pts 16..27 med 21|terms med 14|res/eps med 2.78 p90 4.50 max 8.44
$J_0(100 \pi x)$|II|1e-5|svd+wide1|pts 16..16 med 16|terms med 14|res/eps med 1.27 p90 1.49 max 2.08
$J_0(100 \pi x)$|II|1e-5|upd+wide1|pts 16..16 med 16|terms med 14|res/eps med 1.27 p90 1.49 max 2.08
$J_0(100 \pi x)$|II|1e-5|upd+wide2|pts 16..16 med 16|terms med 15|res/eps med 0.92 p90 0.97 max 1.02
$\sin(x) / x$|I|1e-2|svd|pts 7..9 med 7|terms med 6|res/eps med 0.42 p90 0.48 max 0.84
$\sin(x) / x$|I|1e-2|upd|pts 7..9 med 7|terms med 6|res/eps med 0.38 p90 0.74 max 0.87
$\sin(x) / x$|I|1e-2|svd+wide1|pts 7..8 med 8|terms med 7|res/eps med 0.42 p90 0.75 max 0.80
$\sin(x) / x$|I|1e-2|upd+wide1|pts 7..8 med 8|terms med 7|res/eps med 0.42 p90 0.75 max 0.80
$\sin(x) / x$|I|1e-2|upd+wide2|pts 7..8 med 8|terms med 7|res/eps med 0.42 p90 0.42 max 0.42
$\sin(x) / x$|I|1e-3|svd|pts 9..13 med 11|terms med 9|res/eps med 0.53 p90 0.64 max 1.22
$\sin(x) / x$|I|1e-3|upd|pts 9..11 med 9|terms med 8|res/eps med 0.64 p90 3.52 max 5.68
$\sin(x) / x$|I|1e-3|svd+wide1|pts 9..10 med 10|terms med 9|res/eps med 0.64 p90 3.47 max 4.09
$\sin(x) / x$|I|1e-3|upd+wide1|pts 9..10 med 10|terms med 9|res/eps med 0.64 p90 3.47 max 4.09
$\sin(x) / x$|I|1e-3|upd+wide2|pts 9..10 med 10|terms med 9|res/eps med 0.63 p90 0.63 max 0.63
$\sin(x) / x$|I|1e-4|svd|pts 12..17 med 13|terms med 11|res/eps med 0.35 p90 0.47 max 2.95
$\sin(x) / x$|I|1e-4|upd|pts 11..13 med 13|terms med 11|res/eps med 0.44 p90 4.78 max 28.83
$\sin(x) / x$|I|1e-4|svd+wide1|pts 11..12 med 12|terms med 11|res/eps med 0.39 p90 23.69 max 44.01
$\sin(x) / x$|I|1e-4|upd+wide1|pts 11..12 med 12|terms med 11|res/eps med 0.39 p90 23.69 max 44.01
$\sin(x) / x$|I|1e-4|upd+wide2|pts 11..12 med 12|terms med 11|res/eps med 0.36 p90 0.37 max 0.85
$\sin(x) / x$|I|1e-5|svd|pts 12..19 med 17|terms med 15|res/eps med 0.51 p90 3.17 max 3.67
$\sin(x) / x$|I|1e-5|upd|pts 12..17 med 13|terms med 11|res/eps med 2.26 p90 5.81 max 39.82
$\sin(x) / x$|I|1e-5|svd+wide1|pts 12..15 med 12|terms med 11|res/eps med 3.18 p90 88.46 max 299.54
$\sin(x) / x$|I|1e-5|upd+wide1|pts 12..15 med 12|terms med 11|res/eps med 3.18 p90 88.46 max 299.54
$\sin(x) / x$|I|1e-5|upd+wide2|pts 12..15 med 12|terms med 11|res/eps med 3.03 p90 3.10 max 3.66
$\sin(x) / x$|II|1e-2|svd|pts 7..9 med 7|terms med 6|res/eps med 0.29 p90 0.46 max 0.46
$\sin(x) / x$|II|1e-2|upd|pts 7..9 med 7|terms med 6|res/eps med 0.29 p90 0.45 max 0.46
$\sin(x) / x$|II|1e-2|svd+wide1|pts 7..8 med 8|terms med 7|res/eps med 0.45 p90 0.46 max 0.46
$\sin(x) / x$|II|1e-2|upd+wide1|pts 7..8 med 8|terms med 7|res/eps med 0.45 p90 0.46 max 0.46
$\sin(x) / x$|II|1e-2|upd+wide2|pts 7..8 med 8|terms med 7|res/eps med 0.46 p90 0.46 max 0.46
$\sin(x) / x$|II|1e-3|svd|pts 9..13 med 11|terms med 10|res/eps med 0.04 p90 0.82 max 0.83
$\sin(x) / x$|II|1e-3|upd|pts 9..11 med 9|terms med 8|res/eps med 0.25 p90 0.81 max 0.83
$\sin(x) / x$|II|1e-3|svd+wide1|pts 9..10 med 10|terms med 9|res/eps med 0.81 p90 0.82 max 0.83
$\sin(x) / x$|II|1e-3|upd+wide1|pts 9..10 med 10|terms med 9|res/eps med 0.81 p90 0.82 max 0.83
$\sin(x) / x$|II|1e-3|upd+wide2|pts 9..10 med 10|terms med 9|res/eps med 0.81 p90 0.81 max 0.81
$\sin(x) / x$|II|1e-4|svd|pts 12..17 med 13|terms med 11|res/eps med 0.44 p90 0.55 max 0.75
$\sin(x) / x$|II|1e-4|upd|pts 11..13 med 13|terms med 11|res/eps med 0.44 p90 0.61 max 0.71
$\sin(x) / x$|II|1e-4|svd+wide1|pts 11..12 med 12|terms med 11|res/eps med 0.40 p90 0.50 max 0.57
$\sin(x) / x$|II|1e-4|upd+wide1|pts 11..12 med 12|terms med 11|res/eps med 0.40 p90 0.50 max 0.57
$\sin(x) / x$|II|1e-4|upd+wide2|pts 11..12 med 12|terms med 11|res/eps med 0.44 p90 0.45 max 0.46
$\sin(x) / x$|II|1e-5|svd|pts 12..19 med 17|terms med 11|res/eps med 3.35 p90 4.36 max 10.15
$\sin(x) / x$|II|1e-5|upd|pts 12..17 med 13|terms med 11|res/eps med 3.25 p90 4.80 max 6.98
$\sin(x) / x$|II|1e-5|svd+wide1|pts 12..15 med 12|terms med 11|res/eps med 4.07 p90 5.10 max 6.04
$\sin(x) / x$|II|1e-5|upd+wide1|pts 12..15 med 12|terms med 11|res/eps med 4.07 p90 5.10 max 6.04
$\sin(x) / x$|II|1e-5|upd+wide2|pts 12..15 med 12|terms med 11|res/eps med 3.70 p90 3.78 max 3.84
$x^2 e^{-x^2/2}$|I|1e-2|svd|pts 5..5 med 5|terms med 4|res/eps med 1.60 p90 1.60 max 1.60
$x^2 e^{-x^2/2}$|I|1e-2|upd|pts 5..5 med 5|terms med 4|res/eps med 1.60 p90 1.60 max 1.60
$x^2 e^{-x^2/2}$|I|1e-2|svd+wide1|pts 5..5 med 5|terms med 4|res/eps med 1.60 p90 1.60 max 1.60
$x^2 e^{-x^2/2}$|I|1e-2|upd+wide1|pts 5..5 med 5|terms med 4|res/eps med 1.60 p90 1.60 max 1.60
$x^2 e^{-x^2/2}$|I|1e-2|upd+wide2|pts 5..5 med 5|terms med 4|res/eps med 1.60 p90 1.60 max 1.60
$x^2 e^{-x^2/2}$|I|1e-3|svd|pts 7..7 med 7|terms med 6|res/eps med 1.17 p90 1.17 max 1.17
$x^2 e^{-x^2/2}$|I|1e-3|upd|pts 7..7 med 7|terms med 6|res/eps med 1.17 p90 1.17 max 1.17
$x^2 e^{-x^2/2}$|I|1e-3|svd+wide1|pts 7..7 med 7|terms med 6|res/eps med 1.17 p90 1.17 max 1.17
$x^2 e^{-x^2/2}$|I|1e-3|upd+wide1|pts 7..7 med 7|terms med 6|res/eps med 1.17 p90 1.17 max 1.17
$x^2 e^{-x^2/2}$|I|1e-3|upd+wide2|pts 7..7 med 7|terms med 6|res/eps med 1.17 p90 1.17 max 1.17
$x^2 e^{-x^2/2}$|I|1e-4|svd|pts 8..9 med 9|terms med 7|res/eps med 0.25 p90 0.47 max 0.54
$x^2 e^{-x^2/2}$|I|1e-4|upd|pts 8..9 med 9|terms med 7|res/eps med 0.25 p90 0.43 max 0.55
$x^2 e^{-x^2/2}$|I|1e-4|svd+wide1|pts 8..9 med 8|terms med 7|res/eps med 0.46 p90 0.51 max 0.55
$x^2 e^{-x^2/2}$|I|1e-4|upd+wide1|pts 8..9 med 8|terms med 7|res/eps med 0.46 p90 0.51 max 0.55
$x^2 e^{-x^2/2}$|I|1e-4|upd+wide2|pts 8..9 med 8|terms med 7|res/eps med 0.46 p90 0.50 max 0.54
$x^2 e^{-x^2/2}$|I|1e-5|svd|pts 8..9 med 9|terms med 7|res/eps med 2.12 p90 3.95 max 4.48
$x^2 e^{-x^2/2}$|I|1e-5|upd|pts 8..9 med 9|terms med 7|res/eps med 2.12 p90 3.62 max 4.59
$x^2 e^{-x^2/2}$|I|1e-5|svd+wide1|pts 8..9 med 8|terms med 7|res/eps med 3.84 p90 4.27 max 4.61
$x^2 e^{-x^2/2}$|I|1e-5|upd+wide1|pts 8..9 med 8|terms med 7|res/eps med 3.84 p90 4.27 max 4.61
$x^2 e^{-x^2/2}$|I|1e-5|upd+wide2|pts 8..9 med 8|terms med 7|res/eps med 3.84 p90 4.17 max 4.49
$x^2 e^{-x^2/2}$|II|1e-2|svd|pts 5..5 med 5|terms med 4|res/eps med 0.46 p90 0.46 max 0.46
$x^2 e^{-x^2/2}$|II|1e-2|upd|pts 5..5 med 5|terms med 4|res/eps med 0.46 p90 0.46 max 0.46
$x^2 e^{-x^2/2}$|II|1e-2|svd+wide1|pts 5..5 med 5|terms med 4|res/eps med 0.46 p90 0.46 max 0.46
$x^2 e^{-x^2/2}$|II|1e-2|upd+wide1|pts 5..5 med 5|terms med 4|res/eps med 0.46 p90 0.46 max 0.46
$x^2 e^{-x^2/2}$|II|1e-2|upd+wide2|pts 5..5 med 5|terms med 4|res/eps med 0.46 p90 0.46 max 0.46
$x^2 e^{-x^2/2}$|II|1e-3|svd|pts 7..7 med 7|terms med 6|res/eps med 0.34 p90 0.34 max 0.34
$x^2 e^{-x^2/2}$|II|1e-3|upd|pts 7..7 med 7|terms med 6|res/eps med 0.34 p90 0.34 max 0.34
$x^2 e^{-x^2/2}$|II|1e-3|svd+wide1|pts 7..7 med 7|terms med 6|res/eps med 0.34 p90 0.34 max 0.34
$x^2 e^{-x^2/2}$|II|1e-3|upd+wide1|pts 7..7 med 7|terms med 6|res/eps med 0.34 p90 0.34 max 0.34
$x^2 e^{-x^2/2}$|II|1e-3|upd+wide2|pts 7..7 med 7|terms med 6|res/eps med 0.34 p90 0.34 max 0.34
$x^2 e^{-x^2/2}$|II|1e-4|svd|pts 8..9 med 9|terms med 8|res/eps med 0.09 p90 0.73 max 0.78
$x^2 e^{-x^2/2}$|II|1e-4|upd|pts 8..9 med 9|terms med 8|res/eps med 0.08 p90 0.71 max 0.77
$x^2 e^{-x^2/2}$|II|1e-4|svd+wide1|pts 8..9 med 8|terms med 7|res/eps med 0.71 p90 0.77 max 0.80
$x^2 e^{-x^2/2}$|II|1e-4|upd+wide1|pts 8..9 med 8|terms med 7|res/eps med 0.71 p90 0.77 max 0.80
$x^2 e^{-x^2/2}$|II|1e-4|upd+wide2|pts 8..9 med 8|terms med 7|res/eps med 0.72 p90 0.77 max 0.83
$x^2 e^{-x^2/2}$|II|1e-5|svd|pts 8..9 med 9|terms med 8|res/eps med 0.76 p90 6.05 max 6.48
$x^2 e^{-x^2/2}$|II|1e-5|upd|pts 8..9 med 9|terms med 8|res/eps med 0.70 p90 5.89 max 6.43
$x^2 e^{-x^2/2}$|II|1e-5|svd+wide1|pts 8..9 med 8|terms med 7|res/eps med 5.89 p90 6.41 max 6.70
$x^2 e^{-x^2/2}$|II|1e-5|upd+wide1|pts 8..9 med 8|terms med 7|res/eps med 5.89 p90 6.41 max 6.70
$x^2 e^{-x^2/2}$|II|1e-5|upd+wide2|pts 8..9 med 8|terms med 7|res/eps med 6.00 p90 6.40 max 6.96
$H_0^{(1)}(1 + x)$|I|1e-2|svd|pts 4..4 med 4|terms med 3|res/eps med 4.17 p90 4.17 max 4.18
$H_0^{(1)}(1 + x)$|I|1e-2|upd|pts 4..4 med 4|terms med 3|res/eps med 4.17 p90 4.17 max 4.17
$H_0^{(1)}(1 + x)$|I|1e-2|svd+wide1|pts 4..4 med 4|terms med 3|res/eps med 4.17 p90 4.17 max 4.17
$H_0^{(1)}(1 + x)$|I|1e-2|upd+wide1|pts 4..4 med 4|terms med 3|res/eps med 4.17 p90 4.17 max 4.17
$H_0^{(1)}(1 + x)$|I|1e-2|upd+wide2|pts 4..4 med 4|terms med 3|res/eps med 4.17 p90 4.17 max 4.17
$H_0^{(1)}(1 + x)$|I|1e-3|svd|pts 5..5 med 5|terms med 4|res/eps med 6.80 p90 6.81 max 6.84
$H_0^{(1)}(1 + x)$|I|1e-3|upd|pts 5..5 med 5|terms med 4|res/eps med 6.80 p90 6.81 max 6.81
$H_0^{(1)}(1 + x)$|I|1e-3|svd+wide1|pts 5..5 med 5|terms med 4|res/eps med 6.80 p90 6.81 max 6.81
$H_0^{(1)}(1 + x)$|I|1e-3|upd+wide1|pts 5..5 med 5|terms med 4|res/eps med 6.80 p90 6.81 max 6.81
$H_0^{(1)}(1 + x)$|I|1e-3|upd+wide2|pts 5..5 med 5|terms med 4|res/eps med 6.80 p90 6.80 max 6.80
$H_0^{(1)}(1 + x)$|I|1e-4|svd|pts 6..6 med 6|terms med 5|res/eps med 22.30 p90 22.36 max 22.45
$H_0^{(1)}(1 + x)$|I|1e-4|upd|pts 6..6 med 6|terms med 5|res/eps med 22.30 p90 22.37 max 22.49
$H_0^{(1)}(1 + x)$|I|1e-4|svd+wide1|pts 6..6 med 6|terms med 5|res/eps med 22.30 p90 22.37 max 22.44
$H_0^{(1)}(1 + x)$|I|1e-4|upd+wide1|pts 6..6 med 6|terms med 5|res/eps med 22.30 p90 22.37 max 22.44
$H_0^{(1)}(1 + x)$|I|1e-4|upd+wide2|pts 6..6 med 6|terms med 5|res/eps med 22.29 p90 22.30 max 22.30
$H_0^{(1)}(1 + x)$|I|1e-5|svd|pts 8..8 med 8|terms med 7|res/eps med 5.75 p90 6.43 max 7.07
$H_0^{(1)}(1 + x)$|I|1e-5|upd|pts 8..8 med 8|terms med 7|res/eps med 5.77 p90 6.42 max 7.12
$H_0^{(1)}(1 + x)$|I|1e-5|svd+wide1|pts 8..8 med 8|terms med 7|res/eps med 5.74 p90 6.40 max 6.80
$H_0^{(1)}(1 + x)$|I|1e-5|upd+wide1|pts 8..8 med 8|terms med 7|res/eps med 5.74 p90 6.40 max 6.80
$H_0^{(1)}(1 + x)$|I|1e-5|upd+wide2|pts 8..8 med 8|terms med 7|res/eps med 5.82 p90 6.05 max 6.24
$H_0^{(1)}(1 + x)$|II|1e-2|svd|pts 4..4 med 4|terms med 3|res/eps med 4.00 p90 4.00 max 4.00
$H_0^{(1)}(1 + x)$|II|1e-2|upd|pts 4..4 med 4|terms med 3|res/eps med 4.00 p90 4.00 max 4.00
$H_0^{(1)}(1 + x)$|II|1e-2|svd+wide1|pts 4..4 med 4|terms med 3|res/eps med 4.00 p90 4.00 max 4.00
$H_0^{(1)}(1 + x)$|II|1e-2|upd+wide1|pts 4..4 med 4|terms med 3|res/eps med 4.00 p90 4.00 max 4.00
$H_0^{(1)}(1 + x)$|II|1e-2|upd+wide2|pts 4..4 med 4|terms med 3|res/eps med 4.00 p90 4.00 max 4.00
$H_0^{(1)}(1 + x)$|II|1e-3|svd|pts 5..5 med 5|terms med 4|res/eps med 5.98 p90 6.00 max 6.01
$H_0^{(1)}(1 + x)$|II|1e-3|upd|pts 5..5 med 5|terms med 4|res/eps med 5.98 p90 6.00 max 6.01
$H_0^{(1)}(1 + x)$|II|1e-3|svd+wide1|pts 5..5 med 5|terms med 4|res/eps med 5.98 p90 6.00 max 6.01
$H_0^{(1)}(1 + x)$|II|1e-3|upd+wide1|pts 5..5 med 5|terms med 4|res/eps med 5.98 p90 6.00 max 6.01
$H_0^{(1)}(1 + x)$|II|1e-3|upd+wide2|pts 5..5 med 5|terms med 4|res/eps med 5.98 p90 5.98 max 5.98
$H_0^{(1)}(1 + x)$|II|1e-4|svd|pts 6..6 med 6|terms med 5|res/eps med 16.51 p90 16.65 max 16.80
$H_0^{(1)}(1 + x)$|II|1e-4|upd|pts 6..6 med 6|terms med 5|res/eps med 16.51 p90 16.65 max 16.80
$H_0^{(1)}(1 + x)$|II|1e-4|svd+wide1|pts 6..6 med 6|terms med 5|res/eps med 16.51 p90 16.65 max 16.80
$H_0^{(1)}(1 + x)$|II|1e-4|upd+wide1|pts 6..6 med 6|terms med 5|res/eps med 16.51 p90 16.65 max 16.80
$H_0^{(1)}(1 + x)$|II|1e-4|upd+wide2|pts 6..6 med 6|terms med 5|res/eps med 16.59 p90 16.60 max 16.61
$H_0^{(1)}(1 + x)$|II|1e-5|svd|pts 8..8 med 8|terms med 7|res/eps med 4.00 p90 5.74 max 7.31
$H_0^{(1)}(1 + x)$|II|1e-5|upd|pts 8..8 med 8|terms med 7|res/eps med 3.98 p90 5.74 max 7.31
$H_0^{(1)}(1 + x)$|II|1e-5|svd+wide1|pts 8..8 med 8|terms med 7|res/eps med 3.98 p90 5.74 max 7.31
$H_0^{(1)}(1 + x)$|II|1e-5|upd+wide1|pts 8..8 med 8|terms med 7|res/eps med 3.98 p90 5.74 max 7.31
$H_0^{(1)}(1 + x)$|II|1e-5|upd+wide2|pts 8..8 med 8|terms med 7|res/eps med 2.24 p90 2.44 max 2.59
$e^{-(x - 4)^2/2 + 1|I|1e-2|svd|pts 8..8 med 8|terms med 7|res/eps med 3.56 p90 3.56 max 3.56
$e^{-(x - 4)^2/2 + 1|I|1e-2|upd|pts 8..8 med 8|terms med 7|res/eps med 3.56 p90 3.56 max 3.56
$e^{-(x - 4)^2/2 + 1|I|1e-2|svd+wide1|pts 8..8 med 8|terms med 7|res/eps med 3.56 p90 3.56 max 3.56
$e^{-(x - 4)^2/2 + 1|I|1e-2|upd+wide1|pts 8..8 med 8|terms med 7|res/eps med 3.56 p90 3.56 max 3.56
$e^{-(x - 4)^2/2 + 1|I|1e-2|upd+wide2|pts 8..8 med 8|terms med 7|res/eps med 3.56 p90 3.56 max 3.56
$e^{-(x - 4)^2/2 + 1|I|1e-3|svd|pts 9..9 med 9|terms med 8|res/eps med 6.35 p90 6.36 max 6.37
$e^{-(x - 4)^2/2 + 1|I|1e-3|upd|pts 9..9 med 9|terms med 8|res/eps med 6.35 p90 6.36 max 6.37
$e^{-(x - 4)^2/2 + 1|I|1e-3|svd+wide1|pts 9..9 med 9|terms med 8|res/eps med 6.35 p90 6.36 max 6.37
$e^{-(x - 4)^2/2 + 1|I|1e-3|upd+wide1|pts 9..9 med 9|terms med 8|res/eps med 6.35 p90 6.36 max 6.37
$e^{-(x - 4)^2/2 + 1|I|1e-3|upd+wide2|pts 9..9 med 9|terms med 8|res/eps med 6.34 p90 6.35 max 6.35
$e^{-(x - 4)^2/2 + 1|I|1e-4|svd|pts 11..11 med 11|terms med 10|res/eps med 5.59 p90 5.69 max 5.82
$e^{-(x - 4)^2/2 + 1|I|1e-4|upd|pts 11..11 med 11|terms med 10|res/eps med 5.58 p90 5.70 max 5.81
$e^{-(x - 4)^2/2 + 1|I|1e-4|svd+wide1|pts 11..11 med 11|terms med 10|res/eps med 5.58 p90 5.70 max 5.83
$e^{-(x - 4)^2/2 + 1|I|1e-4|upd+wide1|pts 11..11 med 11|terms med 10|res/eps med 5.58 p90 5.70 max 5.83
$e^{-(x - 4)^2/2 + 1|I|1e-4|upd+wide2|pts 11..11 med 11|terms med 10|res/eps med 5.60 p90 5.69 max 5.83
$e^{-(x - 4)^2/2 + 1|I|1e-5|svd|pts 12..12 med 12|terms med 11|res/eps med 2.04 p90 2.60 max 3.76
$e^{-(x - 4)^2/2 + 1|I|1e-5|upd|pts 12..12 med 12|terms med 11|res/eps med 2.06 p90 2.55 max 4.54
$e^{-(x - 4)^2/2 + 1|I|1e-5|svd+wide1|pts 12..12 med 12|terms med 11|res/eps med 2.04 p90 2.49 max 3.29
$e^{-(x - 4)^2/2 + 1|I|1e-5|upd+wide1|pts 12..12 med 12|terms med 11|res/eps med 2.04 p90 2.49 max 3.29
$e^{-(x - 4)^2/2 + 1|I|1e-5|upd+wide2|pts 12..12 med 12|terms med 11|res/eps med 2.01 p90 2.42 max 3.19
$e^{-(x - 4)^2/2 + 1|II|1e-2|svd|pts 8..8 med 8|terms med 7|res/eps med 0.62 p90 0.62 max 0.62
$e^{-(x - 4)^2/2 + 1|II|1e-2|upd|pts 8..8 med 8|terms med 7|res/eps med 0.62 p90 0.62 max 0.62
$e^{-(x - 4)^2/2 + 1|II|1e-2|svd+wide1|pts 8..8 med 8|terms med 7|res/eps med 0.62 p90 0.62 max 0.62
$e^{-(x - 4)^2/2 + 1|II|1e-2|upd+wide1|pts 8..8 med 8|terms med 7|res/eps med 0.62 p90 0.62 max 0.62
$e^{-(x - 4)^2/2 + 1|II|1e-2|upd+wide2|pts 8..8 med 8|terms med 7|res/eps med 0.62 p90 0.62 max 0.62
$e^{-(x - 4)^2/2 + 1|II|1e-3|svd|pts 9..9 med 9|terms med 8|res/eps med 2.88 p90 2.89 max 2.90
$e^{-(x - 4)^2/2 + 1|II|1e-3|upd|pts 9..9 med 9|terms med 8|res/eps med 2.88 p90 2.89 max 2.90
$e^{-(x - 4)^2/2 + 1|II|1e-3|svd+wide1|pts 9..9 med 9|terms med 8|res/eps med 2.88 p90 2.89 max 2.90
$e^{-(x - 4)^2/2 + 1|II|1e-3|upd+wide1|pts 9..9 med 9|terms med 8|res/eps med 2.88 p90 2.89 max 2.90
$e^{-(x - 4)^2/2 + 1|II|1e-3|upd+wide2|pts 9..9 med 9|terms med 8|res/eps med 2.88 p90 2.88 max 2.88
$e^{-(x - 4)^2/2 + 1|II|1e-4|svd|pts 11..11 med 11|terms med 10|res/eps med 1.30 p90 1.41 max 1.50
$e^{-(x - 4)^2/2 + 1|II|1e-4|upd|pts 11..11 med 11|terms med 10|res/eps med 1.30 p90 1.41 max 1.50
$e^{-(x - 4)^2/2 + 1|II|1e-4|svd+wide1|pts 11..11 med 11|terms med 10|res/eps med 1.30 p90 1.41 max 1.50
$e^{-(x - 4)^2/2 + 1|II|1e-4|upd+wide1|pts 11..11 med 11|terms med 10|res/eps med 1.30 p90 1.41 max 1.50
$e^{-(x - 4)^2/2 + 1|II|1e-4|upd+wide2|pts 11..11 med 11|terms med 10|res/eps med 1.30 p90 1.36 max 1.41
$e^{-(x - 4)^2/2 + 1|II|1e-5|svd|pts 12..12 med 12|terms med 11|res/eps med 2.65 p90 3.44 max 4.23
$e^{-(x - 4)^2/2 + 1|II|1e-5|upd|pts 12..12 med 12|terms med 11|res/eps med 2.66 p90 3.39 max 4.37
$e^{-(x - 4)^2/2 + 1|II|1e-5|svd+wide1|pts 12..12 med 12|terms med 11|res/eps med 2.58 p90 3.32 max 4.10
$e^{-(x - 4)^2/2 + 1|II|1e-5|upd+wide1|pts 12..12 med 12|terms med 11|res/eps med 2.58 p90 3.32 max 4.10
$e^{-(x - 4)^2/2 + 1|II|1e-5|upd+wide2|pts 12..12 med 12|terms med 11|res/eps med 2.53 p90 2.96 max 3.29
$\sin(101 \pi x) / (|I|1e-2|svd|pts 20..29 med 24|terms med 18|res/eps med 39.31 p90 49.54 max 69.52
$\sin(101 \pi x) / (|I|1e-2|upd|pts 18..28 med 23|terms med 18|res/eps med 40.89 p90 51.75 max 64.48
$\sin(101 \pi x) / (|I|1e-2|svd+wide1|pts 19..31 med 28|terms med 21|res/eps med 37.43 p90 49.89 max 68.74
$\sin(101 \pi x) / (|I|1e-2|upd+wide1|pts 19..31 med 28|terms med 21|res/eps med 37.43 p90 49.89 max 68.74
$\sin(101 \pi x) / (|I|1e-2|upd+wide2|pts 19..31 med 28|terms med 21|res/eps med 37.44 p90 51.50 max 68.74
$\sin(101 \pi x) / (|I|1e-3|svd|pts 22..31 med 27|terms med 20|res/eps med 351.19 p90 470.83 max 555.15
$\sin(101 \pi x) / (|I|1e-3|upd|pts 22..32 med 25|terms med 19|res/eps med 341.85 p90 472.87 max 563.45
$\sin(101 \pi x) / (|I|1e-3|svd+wide1|pts 21..32 med 28|terms med 22|res/eps med 368.48 p90 498.23 max 668.75
$\sin(101 \pi x) / (|I|1e-3|upd+wide1|pts 21..32 med 28|terms med 22|res/eps med 368.48 p90 498.23 max 668.75
$\sin(101 \pi x) / (|I|1e-3|upd+wide2|pts 21..32 med 28|terms med 22|res/eps med 374.54 p90 514.98 max 638.37
$\sin(101 \pi x) / (|I|1e-4|svd|pts 26..35 med 30|terms med 23|res/eps med 3034.19 p90 4386.48 max 5551.47
$\sin(101 \pi x) / (|I|1e-4|upd|pts 25..62 med 27|terms med 20|res/eps med 3206.41 p90 4661.56 max 5413.00
$\sin(101 \pi x) / (|I|1e-4|svd+wide1|pts 26..34 med 30|terms med 23|res/eps med 3448.82 p90 4527.71 max 5712.80
$\sin(101 \pi x) / (|I|1e-4|upd+wide1|pts 26..34 med 30|terms med 23|res/eps med 3453.67 p90 4527.71 max 5712.80
$\sin(101 \pi x) / (|I|1e-4|upd+wide2|pts 26..34 med 30|terms med 23|res/eps med 3454.07 p90 4559.87 max 5676.09
$\sin(101 \pi x) / (|I|1e-5|svd|pts 30..41 med 34|terms med 26|res/eps med 21051.30 p90 31876.34 max 34470.27
$\sin(101 \pi x) / (|I|1e-5|upd|pts 27..62 med 31|terms med 24|res/eps med 21521.63 p90 31924.89 max 38873.25
$\sin(101 \pi x) / (|I|1e-5|svd+wide1|pts 29..36 med 32|terms med 25|res/eps med 22629.22 p90 30349.55 max 36242.42
$\sin(101 \pi x) / (|I|1e-5|upd+wide1|pts 29..36 med 32|terms med 25|res/eps med 22629.22 p90 30349.55 max 36242.42
$\sin(101 \pi x) / (|I|1e-5|upd+wide2|pts 29..36 med 32|terms med 25|res/eps med 22734.07 p90 30507.45 max 36297.80
$\sin(101 \pi x) / (|II|1e-2|svd|pts 20..29 med 24|terms med 20|res/eps med 11.57 p90 33.14 max 45.21
$\sin(101 \pi x) / (|II|1e-2|upd|pts 18..28 med 23|terms med 20|res/eps med 13.15 p90 31.85 max 69.78
$\sin(101 \pi x) / (|II|1e-2|svd+wide1|pts 19..31 med 28|terms med 21|res/eps med 13.58 p90 29.45 max 94.75
$\sin(101 \pi x) / (|II|1e-2|upd+wide1|pts 19..31 med 28|terms med 21|res/eps med 13.58 p90 29.45 max 94.75
$\sin(101 \pi x) / (|II|1e-2|upd+wide2|pts 19..31 med 28|terms med 22|res/eps med 21.88 p90 34.84 max 100.26
$\sin(101 \pi x) / (|II|1e-3|svd|pts 22..31 med 27|terms med 20|res/eps med 153.39 p90 324.55 max 430.88
$\sin(101 \pi x) / (|II|1e-3|upd|pts 22..32 med 25|terms med 20|res/eps med 124.38 p90 313.10 max 599.09
$\sin(101 \pi x) / (|II|1e-3|svd+wide1|pts 21..32 med 28|terms med 21|res/eps med 135.64 p90 290.45 max 713.65
$\sin(101 \pi x) / (|II|1e-3|upd+wide1|pts 21..32 med 28|terms med 21|res/eps med 135.64 p90 290.45 max 713.65
$\sin(101 \pi x) / (|II|1e-3|upd+wide2|pts 21..32 med 28|terms med 23|res/eps med 241.82 p90 348.26 max 746.90
$\sin(101 \pi x) / (|II|1e-4|svd|pts 26..35 med 30|terms med 20|res/eps med 1738.00 p90 3294.73 max 4491.94
$\sin(101 \pi x) / (|II|1e-4|upd|pts 25..62 med 27|terms med 21|res/eps med 1545.35 p90 3224.99 max 4268.07
$\sin(101 \pi x) / (|II|1e-4|svd+wide1|pts 26..34 med 30|terms med 21|res/eps med 1373.71 p90 2811.36 max 4336.74
$\sin(101 \pi x) / (|II|1e-4|upd+wide1|pts 26..34 med 30|terms med 21|res/eps med 1373.71 p90 2811.36 max 4336.74
$\sin(101 \pi x) / (|II|1e-4|upd+wide2|pts 26..34 med 30|terms med 24|res/eps med 2400.21 p90 3380.82 max 4226.49
$\sin(101 \pi x) / (|II|1e-5|svd|pts 30..41 med 34|terms med 20|res/eps med 13335.32 p90 26271.42 max 37432.80
$\sin(101 \pi x) / (|II|1e-5|upd|pts 27..62 med 31|terms med 21|res/eps med 15994.77 p90 26753.58 max 35567.27
$\sin(101 \pi x) / (|II|1e-5|svd+wide1|pts 29..36 med 32|terms med 21|res/eps med 10982.34 p90 24607.22 max 34355.46
$\sin(101 \pi x) / (|II|1e-5|upd+wide1|pts 29..36 med 32|terms med 21|res/eps med 10982.34 p90 24607.22 max 34355.46
$\sin(101 \pi x) / (|II|1e-5|upd+wide2|pts 29..36 med 32|terms med 25|res/eps med 20346.91 p90 28376.81 max 34600.35
```

## Threshold of the rebuild (`sweep`)

```text
$1 / (1 + x)$|120|f64|1e-10|tau=1e-1|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 1/4|pivot 9.4e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-1|pts 8 terms 7|res 6.3e-14|appr 2.2e-15|excess 0.1|ratio-1 2e-9|sine 3e-8|rebuild 1/5|pivot 9.4e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-1|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-1|pts 36 terms 34|res 2.8e-14|appr 5.7e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 2/19|pivot 8.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-1|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-1|pts 26 terms 24|res 6.6e-15|appr 6.9e-15|excess 1.2|ratio-1 1e-7|sine 2e-6|rebuild 2/14|pivot 5.2e-3|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-1|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-1|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-1|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-1|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-1|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-1|pts 23 terms 22|res 2.8e-13|appr 7.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 1/23|pivot 6.2e-2|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-1|pts 54 terms 52|res 1.8e-12|appr 6.4e-11|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 2/27|pivot 3.4e-2|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-1|pts 62 terms 61|res 5.8e-13|appr 4.1e-14|excess 0.5|ratio-1 9e-8|sine 4e-8|rebuild 4/31|pivot 3.4e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-10|tau=1e-2|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-2|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-2|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-2|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-2|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-2|pts 26 terms 24|res 6.6e-15|appr 6.9e-15|excess 1.2|ratio-1 1e-7|sine 2e-6|rebuild 2/14|pivot 9.2e-4|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-2|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-2|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-2|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-2|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-2|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-2|pts 24 terms 23|res 1.1e-13|appr 7.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 1/24|pivot 6.1e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-2|pts 54 terms 53|res 1.6e-13|appr 6.2e-12|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot 4.0e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-2|pts 62 terms 60|res 4.2e-13|appr 2.4e-14|excess 0.8|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot 4.0e-3|it 0.0
$1 / (1 + x)$|120|f64|1e-10|tau=1e-4|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-4|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-4|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-4|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-4|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-4|pts 26 terms 24|res 6.6e-15|appr 6.9e-15|excess 0.9|ratio-1 1e-7|sine 2e-6|rebuild 1/14|pivot 6.7e-6|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-4|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-4|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-4|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-4|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-4|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-4|pts 24 terms 23|res 2.2e-13|appr 4.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/24|pivot 3.4e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-4|pts 54 terms 52|res 9.8e-13|appr 8.6e-11|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot 7.7e-5|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-4|pts 62 terms 61|res 5.6e-13|appr 3.5e-14|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot -3.2e-3|it 0.0
$1 / (1 + x)$|120|f64|1e-10|tau=1e-6|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-6|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-6|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-6|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-6|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-6|pts 26 terms 24|res 3.3e-14|appr 1.5e-14|excess 0.9|ratio-1 1e-7|sine 2e-6|rebuild 0/14|pivot 6.7e-6|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-6|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-6|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-6|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-6|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-6|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-6|pts 24 terms 23|res 2.2e-13|appr 4.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/24|pivot 3.4e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-6|pts 54 terms 52|res 9.8e-13|appr 8.6e-11|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot -1.2e-2|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-6|pts 62 terms 61|res 5.6e-13|appr 3.5e-14|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot -1.2e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-10|tau=1e-8|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-8|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-8|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-8|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-8|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-8|pts 26 terms 24|res 3.3e-14|appr 1.5e-14|excess 0.9|ratio-1 1e-7|sine 2e-6|rebuild 0/14|pivot 6.7e-6|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-8|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-8|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-8|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-8|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-8|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-8|pts 24 terms 23|res 2.2e-13|appr 4.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/24|pivot 3.4e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-8|pts 54 terms 52|res 9.8e-13|appr 8.6e-11|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot -1.2e-2|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-8|pts 62 terms 61|res 5.6e-13|appr 3.5e-14|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot -1.2e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-10|tau=1e-12|pts 6 terms 5|res 5.6e-10|appr 3.8e-11|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/4|pivot 8.0e-2|it 0.0
$1 / (1 + x)$|120|f64|1e-17|tau=1e-12|pts 8 terms 7|res 5.5e-14|appr 2.3e-15|excess 0.1|ratio-1 3e-9|sine 2e-8|rebuild 0/5|pivot 7.5e-2|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-10|tau=1e-12|pts 28 terms 27|res 2.3e-10|appr 2.6e-11|excess 0.7|ratio-1 1e-7|sine 3e-7|rebuild 0/15|pivot 3.5e-1|it 0.0
$J_0(100 \pi x)$|1030|f64|1e-17|tau=1e-12|pts 36 terms 34|res 2.6e-14|appr 5.9e-15|excess 0.7|ratio-1 1e-7|sine 7e-6|rebuild 0/19|pivot 1.0e-2|it 0.0
$\sin(x) / x$|1024|f64|1e-10|tau=1e-12|pts 20 terms 19|res 4.1e-11|appr 3.3e-11|excess 0.9|ratio-1 1e-7|sine 3e-8|rebuild 0/11|pivot 1.8e-1|it 0.0
$\sin(x) / x$|1024|f64|1e-17|tau=1e-12|pts 26 terms 24|res 3.3e-14|appr 1.5e-14|excess 0.9|ratio-1 1e-7|sine 2e-6|rebuild 0/14|pivot 6.7e-6|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-10|tau=1e-12|pts 14 terms 13|res 5.5e-11|appr 4.5e-11|excess 0.2|ratio-1 6e-8|sine 1e-7|rebuild 0/8|pivot 7.0e-1|it 0.0
$x^2 e^{-x^2/2}$|256|f64|1e-17|tau=1e-12|pts 18 terms 17|res 2.7e-12|appr 6.9e-15|excess 0.3|ratio-1 6e-8|sine 1e-7|rebuild 0/10|pivot 6.9e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-10|tau=1e-12|pts 14 terms 13|res 8.7e-10|appr 5.9e-11|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/14|pivot 3.3e-1|it 0.0
$H_0^{(1)}(1 + x)$|1024|c64|1e-17|tau=1e-12|pts 19 terms 18|res 1.3e-13|appr 1.2e-14|excess 0.0|ratio-1 3e-7|sine 1e-7|rebuild 0/19|pivot 3.1e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-10|tau=1e-12|pts 19 terms 18|res 1.9e-10|appr 1.4e-11|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/19|pivot 3.2e-1|it 0.0
$e^{-(x - 4)^2/2 + 1.3 i x}$|256|c64|1e-17|tau=1e-12|pts 24 terms 23|res 2.2e-13|appr 4.7e-15|excess 0.0|ratio-1 5e-8|sine 4e-8|rebuild 0/24|pivot 3.4e-3|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-10|tau=1e-12|pts 54 terms 52|res 9.8e-13|appr 8.6e-11|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 1/27|pivot -1.2e-2|it 0.0
$\sin(101 \pi x) / (101 \sin|2000|f64|1e-17|tau=1e-12|pts 62 terms 61|res 5.6e-13|appr 3.5e-14|excess 0.1|ratio-1 9e-8|sine 4e-8|rebuild 2/31|pivot -1.2e-2|it 0.0
```

## Existing tests

470 tests: the library, `espira` and `solver_contract`.

| `PROTO` | failed |
|---|---|
| `0 0 0` | none |
| `2 1 0` | `the_selection_stops_at_eps_in_all_scalars`, `analytic_functions_are_fitted::f32` (sinc) |
| `2 1 1` | `analytic_functions_are_fitted::f32` (sinc) |
| `2 1 2` | `analytic_functions_are_fitted::f32` (`1/(1+t)`; the ratio is that of `f64`) |
