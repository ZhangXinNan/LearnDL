(py312_torch214) ➜  ch02 git:(main) ✗ python demo_profile.py
torch 2.14.1, CPU threads = 12

| device | batch | latency (ms/iter) | throughput (img/s) |
|---|--:|--:|--:|
| cpu | 1 | 0.3505 | 2853 |
| mps | 1 | 0.3565 | 2805 |
| cpu | 8 | 1.0821 | 7393 |
| mps | 8 | 0.3605 | 22192 |
| cpu | 32 | 10.1634 | 3149 |
| mps | 32 | 0.3783 | 84594 |
| cpu | 128 | 38.9863 | 3283 |
| mps | 128 | 0.3819 | 335135 |
| cpu | 512 | 152.2664 | 3363 |
| mps | 512 | 0.7636 | 670475 |
USDT:2026-12-21 17:34:46 72924:169647188 SyncActivityProfilerHandler.cpp:39] profiler_start
USDT:2026-12-21 17:34:46 72924:169647188 SyncActivityProfilerHandler.cpp:46] profiler_stop

#### profiler: cpu, batch=1

--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg       CPU Mem  Self CPU Mem    # of Calls  Total MFLOPs  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
      aten::_slow_conv2d_forward        37.62%      13.590ms        40.43%      14.607ms      48.689us       3.99 MB     -12.49 MB           300            --  
         aten::native_batch_norm        34.56%      12.483ms        36.49%      13.181ms      43.935us       3.99 MB     -65.62 KB           300            --  
                     aten::addmm         9.65%       3.486ms        10.78%       3.895ms      12.983us     519.53 KB     519.53 KB           300       318.771  
                     aten::empty         2.36%     853.229us         2.36%     853.229us       0.356us      16.54 MB      16.54 MB          2400            --  
                 aten::clamp_min         1.81%     654.037us         1.81%     654.037us       1.308us       4.49 MB       4.49 MB           500            --  
              aten::_convolution         1.58%     570.275us        42.86%      15.484ms      51.613us       3.99 MB           0 B           300            --  
    aten::_batch_norm_impl_index         1.37%     493.301us        38.09%      13.759ms      45.865us       3.99 MB           0 B           300            --  
               aten::convolution         1.31%     471.877us        44.17%      15.956ms      53.186us       3.99 MB           0 B           300            --  
                     aten::copy_         1.25%     451.032us         1.25%     451.032us       0.752us           0 B           0 B           600            --  
                    aten::linear         1.06%     383.496us        13.16%       4.755ms      15.848us     519.53 KB           0 B           300            --  
                aten::batch_norm         1.01%     365.375us        39.10%      14.125ms      47.083us       3.99 MB           0 B           300            --  
                    aten::conv2d         0.84%     305.232us        45.01%      16.261ms      54.203us       3.99 MB           0 B           300       148.846  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 36.125ms

USDT:2026-12-21 17:34:46 72924:169647188 SyncActivityProfilerHandler.cpp:39] profiler_start
USDT:2026-12-21 17:34:46 72924:169647188 SyncActivityProfilerHandler.cpp:46] profiler_stop

#### profiler: mps, batch=1

--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg       CPU Mem  Self CPU Mem    # of Calls  Total MFLOPs  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
         aten::native_batch_norm        39.55%      14.206ms        40.88%      14.684ms      48.946us           0 B           0 B           300            --  
                    aten::linear        27.67%       9.941ms        28.12%      10.101ms      33.669us           0 B           0 B           300            --  
          aten::_mps_convolution        21.91%       7.870ms        22.61%       8.123ms      27.076us           0 B           0 B           300            --  
                     aten::empty         2.32%     833.712us         2.32%     833.712us       0.463us           0 B           0 B          1800            --  
                      aten::relu         2.22%     796.972us         3.76%       1.349ms       2.699us           0 B           0 B           500            --  
              aten::_convolution         1.03%     371.689us        23.65%       8.494ms      28.315us           0 B           0 B           300            --  
    aten::_batch_norm_impl_index         0.94%     337.510us        42.00%      15.087ms      50.290us           0 B           0 B           300            --  
                aten::batch_norm         0.87%     313.565us        42.87%      15.400ms      51.335us           0 B           0 B           300            --  
             aten::empty_strided         0.86%     309.451us         0.86%     309.451us       0.619us           0 B           0 B           500            --  
               aten::convolution         0.78%     281.633us        24.43%       8.776ms      29.253us           0 B           0 B           300            --  
                aten::empty_like         0.68%     243.005us         1.54%     552.456us       1.105us           0 B           0 B           500            --  
                    aten::conv2d         0.64%     231.663us        25.08%       9.008ms      30.026us           0 B           0 B           300       148.846  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 35.921ms


