import os
import random
import torch.optim as optim
from ruamel.yaml import YAML
from sklearn.manifold import TSNE

from subjectAlignedModels.SANN import SANN, weight_init
from subjectAlignedModels.SANN_eye import SANN_eye
import torch
from torch.utils.data import Dataset
import numpy as np
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from modalFusionModels.contrastiveModel_IV import EFCL_seed_final
import argparse
import ruamel.yaml as yaml
from optim.optim_factory import create_optimizer
import utils
import sys
from sklearn import preprocessing
import scipy.io as scio
from metric_IV import cal_metrics
from pandas import DataFrame

import matplotlib.pyplot as plt


class Dataset_seed(Dataset):
    def __init__(self, data):
       self.datas = data

    def __getitem__(self, index):
        return self.datas[index]

    def __len__(self):
        return len(self.datas)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def preprocess_dataset(DATA):
    Train_datas = []
    Test_datas = []
    train1 = DATA['S_eeg']
    train2 = DATA['S_eye']
    test1 = DATA['T_eeg']
    test2 = DATA['T_eye']
    train_label = DATA['S_label']
    test_label = DATA['T_label']

    min_max_scaler1 = preprocessing.MinMaxScaler(feature_range=(-1, 1))
    scaler_eeg = min_max_scaler1.fit(train1)
    train_data_eeg = scaler_eeg.transform(train1)
    test_data_eeg = scaler_eeg.transform(test1)
    min_max_scaler2 = preprocessing.MinMaxScaler(feature_range=(-1, 1))
    scaler_eye = min_max_scaler2.fit(train2)
    train_data_eye = scaler_eye.transform(train2)
    test_data_eye = scaler_eye.transform(test2)



    train_size = train_data_eeg.shape[0]
    test_size = test_data_eeg.shape[0]
    # Session1:
    # trail_boundary = [0, 18, 42, 101, 147, 183, 247, 321, 338, 404, 439, 482, 525, 583, 643, 681]
    trail_boundary = [42, 65, 114, 146, 168, 208, 246, 298, 334, 376, 388, 415, 469, 511, 575, 610, 627, 671, 706, 718, 746, 774, 817, 851]
    # Session2:
    # trail_boundary=[0, 59, 106, 122, 153, 185, 199, 259, 316, 346, 370, 416, 445, 468, 522, 541]

    # trail_boundary = [55, 80, 114, 150, 203, 230, 264, 310, 344, 364, 424, 436, 472, 499, 543, 558, 604, 653, 698, 708, 745, 789, 813, 832]

    # Session3:
    # trail_boundary=[0, 72, 88, 129, 151, 164, 223, 244, 262, 319, 390, 445, 474, 525, 557, 601]
    # trail_boundary=[42, 74, 97, 142, 190, 216, 280, 303, 329, 345, 396, 437, 476, 495, 523, 567, 581, 598, 643, 665, 704, 742, 783,822]
    id_sample = 0
    for i in range(train_size):
        example = {}
        example_x = torch.from_numpy(train_data_eeg[i, :])
        example_x = example_x.float()
        example_x = torch.unsqueeze(example_x, 1)

        example_y = torch.from_numpy(train_data_eye[i, :])
        example_y = example_y.float()
        example_y = torch.unsqueeze(example_y, 1)

        example['eeg'] = example_x
        example['eye'] = example_y
        trail_id = 0
        for item_id, item_j in enumerate(trail_boundary):
            if id_sample < item_j:
                trail_id = item_id
                break

        example['idx'] = trail_id
        example['label'] = train_label[0][i]
        id_sample = id_sample + 1
        Train_datas.append(example)

    for i in range(test_size):
        example = {}
        example_x = torch.from_numpy(test_data_eeg[i, :])
        example_x = example_x.float()
        example_y = torch.from_numpy(test_data_eye[i, :])
        example_y = example_y.float()
        example['eeg'] = example_x
        example['eye'] = example_y
        example['idx'] = -1
        example['label'] = test_label[0][i]
        Test_datas.append(example)

    return Train_datas, Test_datas, scaler_eeg, scaler_eye


def Train(model, data_loader, optimizer, epoch, device, config):
    model.train()
    running_correct = 0.0
    for i, data in enumerate(data_loader):
        eeg = data['eeg']
        eye = data['eye']
        idx = data['idx']
        labels = data['label']
        eeg = eeg.to(device, non_blocking=True)
        eye = eye.to(device, non_blocking=True)
        idx = idx.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if epoch > 0 or not config['warm_up']:
            alpha = config['alpha']
        else:
            alpha = config['alpha'] * min(1, i / len(data_loader))

        loss_efc, loss_efm, loss_class, pred = model(eeg, eye, alpha=alpha, idx=idx, labels=labels)
        _, pred_labels = torch.max(pred, 1)
        pred_labels = pred_labels.to(device, non_blocking=True)
        running_correct += torch.sum(pred_labels == labels)

        loss = loss_efc * 0.05 + loss_efm * 0.1 + loss_class

        # loss = loss_contrast  + loss_class

        sys.stdout.flush()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return running_correct


def Test(model, TESTDATA, device, eeg_model, eye_model, scale_eeg, scale_eye):
    eeg_data = TESTDATA['T_eeg'].to(device)
    eye_data = TESTDATA['T_eye'].to(device)
    real_label = TESTDATA['T_label']
    Real_labels = np.squeeze(real_label)
    Real_labels = torch.from_numpy(Real_labels).to(device)

    feature = eeg_model.shallow.s_bn1(eeg_model.shallow.s_fc1(eeg_data))
    feature = eeg_model.shallow.s_drop1(eeg_model.shallow.s_relu1(feature))
    feature = eeg_model.shallow.s_fc2(feature)
    feature = eeg_model.shallow.s_relu2(eeg_model.shallow.s_bn2(feature))
    # T_eeg_trans = feature.cpu().detach().numpy().astype(np.float64)
    # T_eeg_aligned = scale_eeg.transform(T_eeg_trans)
    # T_eeg_aligned = torch.from_numpy(T_eeg_aligned).float().to(device)

    eeg_scale_tensor = torch.tensor(scale_eeg.scale_, dtype=torch.float32, device=feature.device)
    eeg_min_tensor = torch.tensor(scale_eeg.min_, dtype=torch.float32, device=feature.device)
    T_eeg_aligned = feature * eeg_scale_tensor + eeg_min_tensor

    feature = eye_model.shallow.s_bn1(eye_model.shallow.s_fc1(eye_data))
    feature = eye_model.shallow.s_drop1(eye_model.shallow.s_relu1(feature))
    feature = eye_model.shallow.s_fc2(feature)
    feature = eye_model.shallow.s_relu2(eye_model.shallow.s_bn2(feature))

    # T_eye_trans = feature.cpu().detach().numpy().astype(np.float64)
    # T_eye_aligned = scale_eye.transform(T_eye_trans)
    # T_eye_aligned = torch.from_numpy(T_eye_aligned).float().to(device)
    eye_scale_tensor = torch.tensor(scale_eye.scale_, dtype=torch.float32, device=feature.device)
    eye_min_tensor = torch.tensor(scale_eye.min_, dtype=torch.float32, device=feature.device)
    T_eye_aligned = feature * eye_scale_tensor + eye_min_tensor
    model.eval()
    loss_class, logits_fusion = model.model_testforward(T_eeg_aligned, T_eye_aligned, labels=Real_labels)

    prob_fusion = F.softmax(logits_fusion, dim=1)

    eeg_output, _ = eeg_model(input_data=eeg_data, alpha=0)
    prob_eeg = F.softmax(eeg_output, dim=1)

    eye_output = eye_model.shallow(eye_data)
    eye_output = eye_model.deep(eye_output)
    eye_output = eye_model.class_classifier(eye_output)
    prob_eye = F.softmax(eye_output, dim=1)

    All_predict = prob_eeg + prob_eye + prob_fusion
    # All_predict = prob_fusion

    _, All_pred_label = torch.max(All_predict, 1)
    All_correct = torch.sum(All_pred_label == Real_labels)

    _, fusion_pred = torch.max(prob_fusion, 1)
    fusion_correct = torch.sum(fusion_pred == Real_labels)

    _, eeg_pred = torch.max(prob_eeg, 1)
    eeg_correct = torch.sum(eeg_pred == Real_labels)

    _, eye_pred = torch.max(prob_eye, 1)
    eye_correct = torch.sum(eye_pred == Real_labels)

    return Real_labels, fusion_correct, fusion_pred, eeg_correct, eeg_pred, eye_correct, eye_pred, All_correct, All_pred_label
def main_seed(args, config, file_dir, eeg_model_name, eye_model_name, subjectIndex):
    device = torch.device(args.device)
    #  Align DATA
    DATA = scio.loadmat(file_dir)
    S_eeg = DATA['S_eeg']
    S_eeg = torch.from_numpy(S_eeg)
    S_eeg = S_eeg.float()
    S_eye = DATA['S_eye']
    S_eye = torch.from_numpy(S_eye)
    S_eye = S_eye.float()
    S_Label = DATA['S_label']

    T_eeg = DATA['T_eeg']
    T_eeg = torch.from_numpy(T_eeg)
    T_eeg = T_eeg.float()
    T_eye = DATA['T_eye']
    T_eye = torch.from_numpy(T_eye)
    T_eye = T_eye.float()
    T_Label = DATA['T_label']
    PER_LEN = T_Label.shape[1]
    TESTDATA = {'T_eeg': T_eeg, 'T_eye': T_eye, 'T_label': T_Label}

    # load eeg model
    net_eeg = torch.load(eeg_model_name,weights_only=False)
    net_eeg = net_eeg.eval()
    net_eeg.to('cpu')

    feature = net_eeg.shallow.s_bn1(net_eeg.shallow.s_fc1(S_eeg))
    feature = net_eeg.shallow.s_drop1(net_eeg.shallow.s_relu1(feature))
    feature = net_eeg.shallow.s_fc2(feature)
    feature = net_eeg.shallow.s_relu2(net_eeg.shallow.s_bn2(feature))
    S_eeg_trans = feature.detach().numpy()
    S_eeg_trans = S_eeg_trans.astype(np.float64)

    feature = net_eeg.shallow.s_bn1(net_eeg.shallow.s_fc1(T_eeg))
    feature = net_eeg.shallow.s_drop1(net_eeg.shallow.s_relu1(feature))
    feature = net_eeg.shallow.s_fc2(feature)
    feature = net_eeg.shallow.s_relu2(net_eeg.shallow.s_bn2(feature))
    T_eeg_trans = feature.detach().numpy()
    T_eeg_trans = T_eeg_trans.astype(np.float64)

    # load eye model
    net_eye = torch.load(eye_model_name,weights_only=False)
    net_eye = net_eye.eval()
    net_eye.to('cpu')

    feature = net_eye.shallow.s_bn1(net_eye.shallow.s_fc1(S_eye))
    feature = net_eye.shallow.s_drop1(net_eye.shallow.s_relu1(feature))
    feature = net_eye.shallow.s_fc2(feature)
    feature = net_eye.shallow.s_relu2(net_eye.shallow.s_bn2(feature))
    S_eye_trans = feature.detach().numpy()
    S_eye_trans = S_eye_trans.astype(np.float64)


    feature = net_eye.shallow.s_bn1(net_eye.shallow.s_fc1(T_eye))
    feature = net_eye.shallow.s_drop1(net_eye.shallow.s_relu1(feature))
    feature = net_eye.shallow.s_fc2(feature)
    feature = net_eye.shallow.s_relu2(net_eye.shallow.s_bn2(feature))
    T_eye_trans = feature.detach().numpy()
    T_eye_trans = T_eye_trans.astype(np.float64)

    Data = {'S_eeg': S_eeg_trans, 'S_eye': S_eye_trans, 'S_label': S_Label, 'T_eeg': T_eeg_trans, 'T_eye': T_eye_trans,
            'T_label': T_Label}

    Train_datas, Test_datas, scaler_eeg, scaler_eye = preprocess_dataset(Data)
    train_dataset = Dataset_seed(Train_datas)
    # trainData_loader = DataLoader(dataset=train_dataset, batch_size=128, shuffle=True, drop_last=True)

    trainData_loader = DataLoader(
        dataset=train_dataset,
        batch_size=128,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )

    net_eeg.to('cuda:0')
    net_eye.to('cuda:0')
    ########Model#######
    print("-----------------Creating model--------------------")
    print(subjectIndex)
    model = EFCL_seed_final(config=config)
    model = model.to(device)
    arg_opt = utils.AttrDict(config['optimizer'])


    # meta_params = list(model.meta_clf.parameters())
    # meta_param_ids = set(id(p) for p in meta_params)
    # base_params = [p for p in model.parameters() if id(p) not in meta_param_ids]
    #
    # param_groups = [
    #     {'params': base_params, 'lr': arg_opt.lr},
    #     {'params': meta_params, 'lr': arg_opt.lr * 100}
    # ]
    optimizer = optim.AdamW(model.parameters(), lr=arg_opt.lr, weight_decay=arg_opt.weight_decay)



    best_all_correct = 0.0
    best_eeg_correct = 0
    best_eye_correct = 0
    best_fusion_correct = 0
    best_Predict_all = []
    best_label = []
    best_Predict_eeg = []
    best_Predict_eye = []
    best_Predict_fusion = []




    for epoch in range(200):
        running_correct = Train(model, trainData_loader, optimizer, epoch, device, config)
        train_acc = 100 * running_correct / len(train_dataset)

        with torch.no_grad():
            Real_labels, fusion_correct, fusion_pred, eeg_correct, eeg_pred, eye_correct, eye_pred, All_correct, All_pred_label = Test(
                model, TESTDATA, device, net_eeg, net_eye, scaler_eeg, scaler_eye)

        test_acc = 100 * All_correct / PER_LEN
        fusion_acc = 100 * fusion_correct / PER_LEN

        print("\033[0;32;40m Epoch:{},Train Accuracy is:{:.4f}%\033[0m".format(epoch, train_acc))
        print("Test all Accuracy is:{:.4f}%".format(test_acc))
        print("Test fusion only Accuracy is:{:.4f}%".format(fusion_acc))
        print(f"Only EEG Acc: {100 * eeg_correct / PER_LEN:.2f}%")
        print(f"Only EYE Acc: {100 * eye_correct / PER_LEN:.2f}%")
        # total_samples = Real_labels.size(0)
        # print(f"Only EEG Acc: {100 * eeg_correct / total_samples:.2f}%")
        # print(f"Only EYE Acc: {100 * eye_correct / total_samples:.2f}%")
        # current_weights = torch.nn.functional.softmax(model.meta_clf.weights, dim=0)
        # print("Meta Weights [EEG, EYE, Fusion]:", current_weights.tolist())

        fusion_pred_shifted = (fusion_pred + 1) % 4
        shift_correct = torch.sum(fusion_pred_shifted == Real_labels)
        print(f"Shifted Acc: {100 * shift_correct / PER_LEN:.2f}%")
        if All_correct > best_all_correct:


            best_all_correct = All_correct
            best_Predict_all = All_pred_label
            best_label = Real_labels
            best_Predict_eeg = eeg_pred
            best_eeg_correct = eeg_correct
            best_Predict_eye = eye_pred
            best_eye_correct = eye_correct
            best_Predict_fusion = fusion_pred
            best_fusion_correct = fusion_correct

            model_name = 'model_Sub{}_best.pth'.format(subjectIndex)
            os.makedirs('fusion_save_model/frequency_ablation/1/no_alpha', exist_ok=True)
            torch.save(model, os.path.join('fusion_save_model/frequency_ablation/1/no_alpha', model_name))
            current_acc = (All_correct / PER_LEN) * 100
            print('Sub{}, Epoch:{}, now best Acc:{:.2f}%'.format(subjectIndex, epoch, current_acc))
            # torch.save(model, 'fusion_save_model/2/topk_5/model_epoch_final_{}.pth'.format(subjectIndex))


        # =========================================================================

    # best_all_correct = best_all_correct.cpu().numpy()
    # best_eeg_correct = best_eeg_correct.cpu().numpy()
    #     # =========================================================================
    #
    # best_all_correct = float(best_all_correct)
    # best_eeg_correct = float(best_eeg_correct)
    # best_eye_correct = float(best_eye_correct)
    # best_fusion_correct = float(best_fusion_correct)

    final_all_acc = (best_all_correct.item() / PER_LEN) * 100
    final_eeg_acc = (best_eeg_correct.item() / PER_LEN) * 100
    final_eye_acc = (best_eye_correct.item() / PER_LEN) * 100
    final_fusion_acc = (best_fusion_correct.item() / PER_LEN) * 100


    def safe_to_numpy(x):
        if torch.is_tensor(x):
            return x.cpu().numpy()
        return np.array(x)

    best_Predict_all = safe_to_numpy(best_Predict_all)
    best_Predict_eeg = safe_to_numpy(best_Predict_eeg)
    best_Predict_eye = safe_to_numpy(best_Predict_eye)
    best_Predict_fusion = safe_to_numpy(best_Predict_fusion)

    best_label = safe_to_numpy(best_label)
    best_label = best_label.astype(int).tolist()

    print("-------------------Start testing-------------------")
    print("Final ALL Accuracy:{:.4f}".format(100 * best_all_correct / PER_LEN))
    print("only Fusion Accuracy:{:.4f}".format(100 * best_fusion_correct / PER_LEN))

    print("Only EEG Accuracy:{:.4f}".format(100 * best_eeg_correct / PER_LEN))
    print("Only EYE Accuracy:{:.4f}".format(100 * best_eye_correct / PER_LEN))

    return best_label, best_Predict_all, best_Predict_eeg, best_Predict_eye, best_Predict_fusion
