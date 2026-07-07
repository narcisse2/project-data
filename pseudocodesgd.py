Initialize global model parameters w_t

For each round t = 1, 2, ... do:
    Broadcast w_t to all K devices
    
    # Local computation on each device
    For each device k in parallel do:
        Compute local gradient:
        g_t^k = (1 / N^k) * sum( ∇L(x_i^k, y_i^k; w_t) ) for i in range(N^k)
        Send g_t^k to the server

    # Server aggregates gradients and updates global model
    Aggregate global gradient:
    g_t = sum( (N^k / N) * g_t^k ) for k in range(K)
    
    Update global model:
    w_{t+1} = w_t - η * g_t

Return final model w_T
