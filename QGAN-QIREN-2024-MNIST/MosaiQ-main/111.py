import torch
image_size = 5
# 就是在创建一个形状为 (0, image_size) 的空张量，也就是 0 行、image_size 列。
# 你可以把它想象成一个没有任何元素的二维表格，列数是 image_size（在你例子中是 5），但目前没有任何一行数据。
patches = torch.Tensor(0, image_size)
# print(patches)




ordering = []
for i in range(8):
    k = 4 * i
    ordering.append([i, 39-k, 38-k, 37-k, 36-k])
print('ordering', ordering)
flattened_order = [j for sub in ordering for j in sub]
print('flattened_order', flattened_order)







