# X \in R^{n,dS} <- Source Activations
# Y \in R^{n,dT} <- Target Activations
# Y_hat = X A^T + b <- Transfered Source Activations

# Cosine sim
# 1. Relation between Source Data & Target Data
# cos(x_i, y_i) = x_i^T y_i / ||x_i|| ||y_i||
# 2. Relation between Transfered Data & Target Data
# cos(y_hat_i, y_i) = y_hat_i^T y_i / ||y_hat_i|| ||y_i||
# Relation between 1. and 2.
# \delta_cos = \E_i[cos(y_hat_i, y_i )] - \E_i[cos(x_i, y_i )]

# Centered Kernel Alginment
# Formular: CKA(X,Y) = ||X.TY||_F²/ ||X.TX||_F ||Y.TY||_F
# 1. Relation between Source Data & Target Data
# CKA(X,Y)
# 2. Relation between Transfered Data & Target Data
# CKA(Y_hat, Y)
# Relation between 1. and 2.
# \deltaCKA = CKA(Y_hat, Y) - CKA(X,Y)
# CKA_recovery = \deltaCKA / 1- CKA(X,Y)

# Mean Shift / Covariance Difference
# 1. Relation between Source Data & Target Data
# Mean Shift: ||\mu_X - \mu_y ||_2
# Covaraince Difference: || \sigma_X - \sigma_Y ||_F
# 2. Relation between Transfered Data & Target Data
# Mean Shift: ||\mu_y_hat - \mu_y ||_2
# Covaraince Difference: || \sigma_Y_hat - \sigma_Y ||_F
