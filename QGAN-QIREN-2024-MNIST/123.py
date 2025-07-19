# import torch
# fixed_z = torch.randn(3, 6)
# print(fixed_z)

# import torch
# print(torch.cuda.is_available())

# import torch
# print(torch.__version__)          # 应输出 1.12.0
# print(torch.version.cuda)         # 应输出 11.6（或类似）
# print(torch.cuda.is_available())  # 应输出 True

import numpy as np
image_shape = (1, 28, 28)
a = int(np.prod(image_shape))
print(a)