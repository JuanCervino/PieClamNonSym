from datasets.import_dataset import import_dataset, transform_attributes


data = import_dataset('cora', to_undirected=False)
print('\n')
for key in data.keys():
    # print(key)
    try:
        print(key, data[key].shape)
    except AttributeError:
        print(key, "has no shape attribute")


data = import_dataset('citeseer', to_undirected=False)
print('\n')
for key in data.keys():
    # print(key)
    try:
        print(key, data[key].shape)
    except AttributeError:
        print(key, "has no shape attribute")

data = import_dataset('pubmed', to_undirected=False)
print('\n')
for key in data.keys():
    # print(key)
    try:
        print(key, data[key].shape)
    except AttributeError:
        print(key, "has no shape attribute")