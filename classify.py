#!/usr/bin/env python
import numpy as np
import scipy.io
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import colorsys
from sklearn import neighbors
from sklearn import svm
import os
import time

np.random.seed(7)

if not os.path.exists('samples'):
    os.makedirs('samples')

"""
Section 1: Data Loading
"""
mat = scipy.io.loadmat('sat4.mat')
train_x_raw = mat['train_x']
test_x_raw  = mat['test_x']
trainfire_y = mat['train_y']
testfire_y  = mat['test_y']
label_dict = mat['annotations']


"""
Section 2: Data Processing
"""
# UNCOMMENT TO USE SHORTENED DATASETS FOR DEBUGGING
# train_x_raw = train_x_raw[:,:,:,::20]
# test_x_raw = test_x_raw[:,:,:,::20]

train_x = train_x_raw.astype(np.float64) / 255.0
test_x  = test_x_raw.astype(np.float64) / 255.0

train_y = (trainfire_y[0, :]
           + 2 * trainfire_y[1, :]
           + 3 * trainfire_y[2, :]
           + 4 * trainfire_y[3, :]).astype(int)
test_y = (testfire_y[0, :]
          + 2 * testfire_y[1, :]
          + 3 * testfire_y[2, :]
          + 4 * testfire_y[3, :]).astype(int)
train_x_reshape = np.transpose(np.reshape(train_x, (-1, train_x.shape[-1])))
test_x_reshape  = np.transpose(np.reshape(test_x,  (-1, test_x.shape[-1])))
train_x_small = train_x_reshape[::20, :]
train_y_small = train_y[::20]
test_x_small  = test_x_reshape[::20, :]
test_y_small  = test_y[::20]


"""
Section 3: Data Overview
"""
# Create length 4 array of random training set points
num_train = train_x_raw.shape[3]
indices = np.random.choice(num_train, size=4, replace=False)

for i, indx in enumerate(indices):
    raw_img = train_x_raw[:, :, :, indx]  
    rgb_data = raw_img[:, :, :3]         
    nir_data = raw_img[:, :, 3]   
    sample = Image.fromarray(rgb_data.astype(np.uint8))
    sample_nir = Image.fromarray(nir_data.astype(np.uint8))
    sample.save('samples/sample_' + str(i+1) + '.png')
    sample_nir.save('samples/sample_' + str(i+1) + '_nir.png')
    label = train_y[indx]  
    class_name = label_dict[label-1, 1][0]
    print('sample ' + str(i+1) + ' is of class ' + class_name)

# Using the train_y data
class_count = np.zeros(4, dtype=int)
for c in range(4):
    class_count[c] = np.sum(train_y == (c+1))
for i in range(4):
    class_name = label_dict[i, 1][0]
    print('class ' + class_name + ' has %i samples' % class_count[i])

"""
Section 4: How does K affect accuracy?
"""
# Running kNN on different neighbor sizes
start = time.time()
neighbours_range = np.arange(2, 61, 2)
train_acc_knn = np.zeros(neighbours_range.shape)
test_acc_knn = np.zeros(neighbours_range.shape)

for i, number in enumerate(neighbours_range):
    knn = neighbors.KNeighborsClassifier(n_neighbors=number)
    knn.fit(train_x_small, train_y_small)
    train_acc_knn[i] = knn.score(train_x_small, train_y_small)
    test_acc_knn[i] = knn.score(test_x_small, test_y_small)
print('k-NN on pixel values: done in %.2f secs' % (time.time()-start))

plt.figure(figsize=(12, 12))
plt.plot(neighbours_range, train_acc_knn, label='Training Accuracy')
plt.plot(neighbours_range, test_acc_knn, label='Test Accuracy')
plt.xlabel('Num. Neighbors', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.title('k-NN on pixel values', fontsize=16)
plt.grid()
plt.legend(fontsize=16)
plt.savefig('figure1.pdf')
plt.close()

best_k_train = neighbours_range[np.argmax(train_acc_knn)]
best_k_test = neighbours_range[np.argmax(test_acc_knn)]

print('k-NN on pixel values: neighbor size %i maximises training accuracy' %
      best_k_train)
print('k-NN on pixel values: neighbor size %i maximises test accuracy' %
      best_k_test)

knn_best = neighbors.KNeighborsClassifier(n_neighbors=best_k_test)
knn_best.fit(train_x_small, train_y_small)
knn_best_predict = knn_best.predict(test_x_small)  

for cls in range(1, 5): 
    idx_cls = np.where(test_y_small == cls)[0]
    right_candidates = idx_cls[knn_best_predict[idx_cls] == cls]
    wrong_candidates = idx_cls[knn_best_predict[idx_cls] != cls]
    if len(right_candidates) == 0 or len(wrong_candidates) == 0:
        continue  
    right_indx_small = right_candidates[0]
    wrong_indx_small = wrong_candidates[0]
    right_indx_raw = right_indx_small * 20
    wrong_indx_raw = wrong_indx_small * 20
    rgb_data_right = test_x_raw[:, :, :3, right_indx_raw]
    nir_data_right = test_x_raw[:, :, 3, right_indx_raw]
    rgb_data_wrong = test_x_raw[:, :, :3, wrong_indx_raw]
    nir_data_wrong = test_x_raw[:, :, 3, wrong_indx_raw]
    sample_right = Image.fromarray(rgb_data_right.astype(np.uint8))
    sample_right_nir = Image.fromarray(nir_data_right.astype(np.uint8))
    sample_wrong = Image.fromarray(rgb_data_wrong.astype(np.uint8))
    sample_wrong_nir = Image.fromarray(nir_data_wrong.astype(np.uint8))
    sample_right.save('samples/knn_class' + str(cls) + '_right.png')
    sample_right_nir.save('samples/knn_class' + str(cls) + '_right_nir.png')
    sample_wrong.save('samples/knn_class' + str(cls) + '_wrong.png')
    sample_wrong_nir.save('samples/knn_class' + str(cls) + '_wrong_nir.png')

"""
Section 5. SVM accuracy with Regularization
"""
# Running SVM for different regularizaion coefficients
C_list = np.arange(.5, 15.5, .5)
train_acc_svm = np.zeros(C_list.shape)
test_acc_svm = np.zeros(C_list.shape)
start = time.time()

for i, c in enumerate(C_list):
    clf = svm.SVC(C=c, gamma=c/10.0)
    clf.fit(train_x_small, train_y_small)
    train_acc_svm[i] = clf.score(train_x_small, train_y_small)
    test_acc_svm[i] = clf.score(test_x_small, test_y_small)

print('SVM on pixel values: done in %.2f secs' % (time.time()-start))

plt.figure(figsize=(12, 12))
plt.plot(C_list, train_acc_svm, label='Training Accuracy')
plt.plot(C_list, test_acc_svm, label='Test Accuracy')
plt.xlabel('C', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.title('SVM on pixel values', fontsize=16)
plt.grid()
plt.legend(fontsize=16)
plt.savefig('figure2.pdf')
plt.close()

"""
TODO: Section 6. Feature Reduction
"""
# Convert RGB to HSV (preserving NIR)
start = time.time()
train_x_hsv = np.zeros(train_x_raw.shape)
for i in np.arange(train_x_raw.shape[0]):
    for j in np.arange(train_x_raw.shape[1]):
        for k in np.arange(train_x_raw.shape[3]):
            train_x_hsv[i, j, :3, k] = colorsys.rgb_to_hsv(
                train_x_raw[i, j, 0, k] / 255.,
                train_x_raw[i, j, 1, k] / 255.,
                train_x_raw[i, j, 2, k] / 255.
            )

test_x_hsv = np.zeros(test_x_raw.shape)
for i in np.arange(test_x_raw.shape[0]):
    for j in np.arange(test_x_raw.shape[1]):
        for k in np.arange(test_x_raw.shape[3]):
            test_x_hsv[i, j, :3, k] = colorsys.rgb_to_hsv(
                test_x_raw[i, j, 0, k] / 255.,
                test_x_raw[i, j, 1, k] / 255.,
                test_x_raw[i, j, 2, k] / 255.
            )

train_x_hsv[:, :, 3, :] = train_x[:, :, 3, :]
test_x_hsv[:, :, 3, :] = test_x[:, :, 3, :]
train_x_hsv_mean = np.mean(train_x_hsv, axis=(0, 1)) 
train_x_hsv_std = np.std(train_x_hsv, axis=(0, 1))    
train_x_hsv_feature = np.transpose(
    np.concatenate((train_x_hsv_mean, train_x_hsv_std), axis=0)
)  
test_x_hsv_mean = np.mean(test_x_hsv, axis=(0, 1))
test_x_hsv_std = np.std(test_x_hsv, axis=(0, 1))
test_x_hsv_feature = np.transpose(
    np.concatenate((test_x_hsv_mean, test_x_hsv_std), axis=0)
) 

train_x_hsv_feature_max = np.amax(train_x_hsv_feature, axis=0)
train_x_hsv_feature_min = np.amin(train_x_hsv_feature, axis=0)
denom = train_x_hsv_feature_max - train_x_hsv_feature_min
denom[denom == 0] = 1e-12  

train_x_hsv_feature_norm = (train_x_hsv_feature - train_x_hsv_feature_min) / denom
test_x_hsv_feature_norm = (test_x_hsv_feature - train_x_hsv_feature_min) / denom

print('rgb to hsv transform done in %.2f secs' % (time.time()-start))

train_acc_knn_feature = np.zeros(neighbours_range.shape)
test_acc_knn_feature = np.zeros(neighbours_range.shape)
start = time.time()

for i, number in enumerate(neighbours_range):
    knn_feat = neighbors.KNeighborsClassifier(n_neighbors=number)
    knn_feat.fit(train_x_hsv_feature_norm, train_y)
    train_acc_knn_feature[i] = knn_feat.score(train_x_hsv_feature_norm, train_y)
    test_acc_knn_feature[i] = knn_feat.score(test_x_hsv_feature_norm, test_y)

print('k-NN on feature space: done in %.2f secs' % (time.time()-start))

plt.figure(figsize=(12, 12))
plt.plot(neighbours_range, train_acc_knn_feature, label='Training Accuracy')
plt.plot(neighbours_range, test_acc_knn_feature, label='Test Accuracy')
plt.xlabel('Neighbor size', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.title('k-NN on feature space', fontsize=16)
plt.grid()
plt.legend(fontsize=16)
plt.savefig('figure3.pdf')
plt.close()

# Find k
best_k_train = neighbours_range[np.argmax(train_acc_knn_feature)]
best_k_test = neighbours_range[np.argmax(test_acc_knn_feature)]
print('k-NN on features: neighbor size %i maximises training accuracy' %
      best_k_train)
print('k-NN on features: neighbor size %i maximises test accuracy' %
      best_k_test)

# Load
knn_best_feature = neighbors.KNeighborsClassifier(n_neighbors=best_k_test)
knn_best_feature.fit(train_x_hsv_feature_norm, train_y)
knn_best_predict_feature = knn_best_feature.predict(test_x_hsv_feature_norm)

for cls in range(1, 5):
    idx_cls = np.where(test_y == cls)[0]
    right_candidates = idx_cls[knn_best_predict_feature[idx_cls] == cls]
    wrong_candidates = idx_cls[knn_best_predict_feature[idx_cls] != cls]

    if len(right_candidates) == 0 or len(wrong_candidates) == 0:
        continue

    right_indx = right_candidates[0]
    wrong_indx = wrong_candidates[0]

    rgb_data_right = test_x_raw[:, :, :3, right_indx]
    nir_data_right = test_x_raw[:, :, 3, right_indx]
    rgb_data_wrong = test_x_raw[:, :, :3, wrong_indx]
    nir_data_wrong = test_x_raw[:, :, 3, wrong_indx]

    # Save data into images
    sample_right = Image.fromarray(rgb_data_right.astype(np.uint8))
    sample_right_nir = Image.fromarray(nir_data_right.astype(np.uint8))
    sample_wrong = Image.fromarray(rgb_data_wrong.astype(np.uint8))
    sample_wrong_nir = Image.fromarray(nir_data_wrong.astype(np.uint8))

    sample_right.save('samples/knn_feature_class' + str(cls) + '_right.png')
    sample_right_nir.save('samples/knn_feature_class' + str(cls) + '_right_nir.png')
    sample_wrong.save('samples/knn_feature_class' + str(cls) + '_wrong.png')
    sample_wrong_nir.save('samples/knn_feature_class' + str(cls) + '_wrong_nir.png')

# SVM on feature space s
C_list_feature = np.arange(31, 61)
train_acc_svm_feature = np.zeros(C_list_feature.shape)
test_acc_svm_feature = np.zeros(C_list_feature.shape)
start = time.time()

for i, c in enumerate(C_list_feature):
    clf_feat = svm.SVC(C=c, gamma=c/10.0)
    clf_feat.fit(train_x_hsv_feature_norm, train_y)
    train_acc_svm_feature[i] = clf_feat.score(train_x_hsv_feature_norm, train_y)
    test_acc_svm_feature[i] = clf_feat.score(test_x_hsv_feature_norm, test_y)

print('SVM on feature space: done in %.2f secs' % (time.time()-start))

plt.figure(figsize=(12, 12))
plt.plot(C_list_feature, train_acc_svm_feature, label='Training Accuracy')
plt.plot(C_list_feature, test_acc_svm_feature, label='Test Accuracy')
plt.xlabel('C', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.title('SVM on feature space', fontsize=16)
plt.grid()
plt.legend(fontsize=16)
plt.savefig('figure4.pdf')
plt.close()

best_C_train = C_list_feature[np.argmax(train_acc_svm_feature)]
best_C_test = C_list_feature[np.argmax(test_acc_svm_feature)]
print('SVM on features: C=%i maximises training accuracy' % best_C_train)
print('SVM on features: C=%i maximises test accuracy' % best_C_test)
svm_best_feature = svm.SVC(C=best_C_test, gamma=best_C_test/10.0)
svm_best_feature.fit(train_x_hsv_feature_norm, train_y)
svm_best_predict_feature = svm_best_feature.predict(test_x_hsv_feature_norm)


for cls in range(1, 5):
    idx_cls = np.where(test_y == cls)[0]
    right_candidates = idx_cls[svm_best_predict_feature[idx_cls] == cls]
    wrong_candidates = idx_cls[svm_best_predict_feature[idx_cls] != cls]

    if len(right_candidates) == 0 or len(wrong_candidates) == 0:
        continue

    right_indx = right_candidates[0]
    wrong_indx = wrong_candidates[0]

    rgb_data_right = test_x_raw[:, :, :3, right_indx]
    nir_data_right = test_x_raw[:, :, 3, right_indx]
    rgb_data_wrong = test_x_raw[:, :, :3, wrong_indx]
    nir_data_wrong = test_x_raw[:, :, 3, wrong_indx]

    # Convert data into images
    sample_right = Image.fromarray(rgb_data_right.astype(np.uint8))
    sample_right_nir = Image.fromarray(nir_data_right.astype(np.uint8))
    sample_wrong = Image.fromarray(rgb_data_wrong.astype(np.uint8))
    sample_wrong_nir = Image.fromarray(nir_data_wrong.astype(np.uint8))
    sample_right.save('samples/svm_feature_class' + str(cls) + '_right.png')
    sample_right_nir.save('samples/svm_feature_class' + str(cls) + '_right_nir.png')
    sample_wrong.save('samples/svm_feature_class' + str(cls) + '_wrong.png')
    sample_wrong_nir.save('samples/svm_feature_class' + str(cls) + '_wrong_nir.png')

SV_indx = svm_best_feature.support_ 
print('there are %i support vectors' % SV_indx.shape[0])

# pick 4 random support vectors
SV_indx_4 = np.random.choice(SV_indx, size=4, replace=False)
for i in range(4):
    indx = SV_indx_4[i]
    raw_img = train_x_raw[:, :, :, indx]

    # From raw_img get the rgb data and optionally nir data
    rgb_data = raw_img[:, :, :3]
    nir_data = raw_img[:, :, 3]

    # Convert data into images
    sample = Image.fromarray(rgb_data.astype(np.uint8))
    sample_nir = Image.fromarray(nir_data.astype(np.uint8))
    sample.save('samples/support_vector_' + str(i+1) + '.png')
    sample_nir.save('samples/support_vector_' + str(i+1) + '_nir.png')

    label = train_y[indx]
    class_name = label_dict[label-1, 1][0]
    print('support vector ' + str(i+1) + ' is of class ' + class_name)
