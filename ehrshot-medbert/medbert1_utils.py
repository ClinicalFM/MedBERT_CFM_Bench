from termcolor import colored
import math
from sklearn.model_selection import train_test_split
import pandas as pd
import random
import numpy as np
#import tensorflow_hub as hub
from datetime import datetime
import pickle as pkl
import os
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from torch.autograd import Variable
#from torch import optim
import torch.nn.functional as F
from torch import optim
import tqdm
import time
import transformers

from sklearn.metrics import roc_auc_score  
from sklearn.metrics import roc_curve 

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import cm

use_cuda = torch.cuda.is_available()
import transformers
from transformers import BertForSequenceClassification

import sklearn.metrics as m

## ML and Stats 
from sklearn import datasets, linear_model
from sklearn.linear_model import LinearRegression
import sklearn.linear_model  as lm
#import lifelines#.estimation import KaplanMeierFitter
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
#import statsmodels.formula.api as sm
import patsy
from scipy import stats



# Load and prepare the W2V embedding
def load_pretrain_w2vemb(emb_file_pth,emb_dim): 
    df_emb=pd.read_csv(open(emb_file_pth),skiprows=2,sep=' ', header=None)
    df_emb.columns=['Token']+[str(x) for x in range(df_emb.columns.max()+1)][1:]
    missing_tokens=list(set(range(df_emb['Token'].max()+1))-set(df_emb['Token']))
    print(len(missing_tokens),' tokens added in zero vectors')###3529 including 0
    #df_emb = df_emb.append(pd.Series(0, index=df_emb.columns), ignore_index=True) ### use this line to add one row f all 0
    df_emb_comp= pd.concat([df_emb,pd.DataFrame(missing_tokens,columns=['Token'])],sort=False).sort_values(by='Token').fillna(0)
    emb_t = torch.FloatTensor(np.asmatrix(df_emb_comp[df_emb_comp.columns[df_emb_comp.columns.isin([str(x) for x in range(emb_dim+1)][1:])]]))
    print ('pretrained_emb shape : ',emb_t.shape)
    return emb_t


### Below are key functions for  Data prepartion ,formating input data into features, and model defintion 

class PaddingInputExample(object):
  """Fake example so the num input examples is a multiple of the batch size.

  When running eval/predict on the TPU, we need to pad the number of examples
  to be a multiple of the batch size, because the TPU requires a fixed batch
  size. The alternative is to drop the last batch, which is bad because it means
  the entire output data won't be generated.

  We use this class instead of `None` because treating `None` as padding
  battches could cause silent errors.
  """

class InputFeatures(object):
  """A single set of features of data."""

  def __init__(self,
               input_ids,
               input_mask,
               segment_ids,
               label_id,
               input_length):
    self.input_ids = input_ids
    self.input_mask = input_mask
    self.segment_ids = segment_ids
    self.label_id = label_id
    #self.is_real_example = is_real_example
    self.input_length = input_length
    

    
def convert_EHRexamples_to_features(examples,max_seq_length,reverse=True):
    """Convert a set of `InputExample`s to a list of `InputFeatures`."""

    features = []
    for (ex_index, example) in enumerate(examples):
        feature = convert_singleEHR_example(ex_index, example, max_seq_length,reverse=reverse)
        features.append(feature)
    return features

### This is the EHR version

def convert_singleEHR_example(ex_index, example, max_seq_length,reverse=True):
   # if isinstance(example, PaddingInputExample):
   #     return InputFeatures(
   #     input_ids=[0] * max_seq_length,
   #     input_mask=[0] * max_seq_length,
    #    segment_ids=[0] * max_seq_length,
    #    label_id=0,
    #    input_length=0)
    input_ids=example[2]
    segment_ids=example[3]
    label_id=example[1]
    input_length=len(example[2])

  # The mask has 1 for real tokens and 0 for padding tokens. Only real
  # tokens are attended to.
    input_mask = [1] * len(input_ids)

   
  # LR 5/13 Left Truncate longer sequence 
    while len(input_ids) > max_seq_length:
       ##use below condition if data was originally prepared in reverse order
        if reverse:
            input_ids= input_ids[:max_seq_length] 
            input_mask= input_mask[:max_seq_length]
            segment_ids= segment_ids[:max_seq_length]
        else: 
            input_ids= input_ids[-max_seq_length:] 
            input_mask= input_mask[-max_seq_length:]
            segment_ids= segment_ids[-max_seq_length:]
        
        input_length = max_seq_length ### to avoid code errors

    
  # Zero-pad up to the sequence length.
    while len(input_ids) < max_seq_length:
        input_ids.append(0)
        input_mask.append(0)
        segment_ids.append(0)

    assert len(input_ids) == max_seq_length
    assert len(input_mask) == max_seq_length
    assert len(segment_ids) == max_seq_length

  
    feature =[input_ids,input_mask,segment_ids,label_id,input_length]
    return feature

class BERTdataEHR(Dataset):
    def __init__(self, Features):
           
        self.data= Features
  
                                     
    def __getitem__(self, idx, seeDescription = False):

        sample = self.data[idx]
   
        return sample

    def __len__(self):
        return len(self.data)     

         
#customized parts for EHRdataloader
def my_collate(batch):
        all_input_ids = []
        all_input_mask = []
        all_segment_ids = []
        all_label_ids = []
        all_input_length = []

        for feature in batch:
            all_input_ids.append(feature[0])
            all_input_mask.append(feature[1])
            all_segment_ids.append(feature[2])
            all_label_ids.append(feature[3])
            all_input_length.append(feature[4])
        return [all_input_ids, all_input_mask,all_segment_ids,all_label_ids,all_input_length]
            
'''
def iter_batch2(iterable, samplesize):
    results = []
    iterator = iter(iterable)
    # Fill in the first samplesize elements:
    for _ in range(samplesize):
        results.append(iterator.__next__())
    random.shuffle(results)  
    return results
'''
class BERTdataEHRloader(DataLoader):
    def __init__(self, dataset, batch_size=128, shuffle=False, sampler=None, batch_sampler=None,
                 num_workers=0, collate_fn=my_collate, pin_memory=False, drop_last=False,
                 timeout=0, worker_init_fn=None):
        DataLoader.__init__(self, dataset, batch_size=batch_size, shuffle=False, sampler=None, batch_sampler=None,
                 num_workers=0, collate_fn=my_collate, pin_memory=False, drop_last=False,
                 timeout=0, worker_init_fn=None)
        self.collate_fn = collate_fn


def timeSince(since):
   now = time.time()
   s = now - since
   m = math.floor(s / 60)
   s -= m * 60
   return '%dm %ds' % (m, s)

def trainsample(sample, model, optimizer, criterion = nn.BCELoss()): 
    model.train() ## LR added Jul 10, that is the right implementation
    model.zero_grad()
#     output,label_tensor = model(sample)   
#     loss = criterion(output, label_tensor)    
#     loss.backward()   
#     optimizer.step()
#     print(loss.item())
    
    start = time.time()
    output, label_tensor = model(sample)
    print('Forward:', time.time() - start)

    start = time.time()
    loss = criterion(output, label_tensor)
    loss.backward()
    print('Backward:', time.time() - start)

    start = time.time()
    optimizer.step()
    print('Optimizer step:', time.time() - start)

    return output, loss.item()


#train with loaders

def trainbatches(mbs_list, model, optimizer, shuffle = True):#,we dont need this print print_every = 10, plot_every = 5): 
    current_loss = 0
    all_losses =[]
    plot_every = 5
    n_iter = 0 
    if shuffle: 
        random.shuffle(mbs_list)
        
    for i,batch in enumerate(mbs_list):
        output, loss = trainsample(batch, model, optimizer, criterion = nn.BCELoss())
        current_loss += loss
        n_iter +=1
    
        if n_iter % plot_every == 0:
            all_losses.append(current_loss/plot_every)
            current_loss = 0    
    return current_loss, all_losses 



def calculate_auc(model, mbs_list, which_model = 'RNN', shuffle = True): # batch_size= 128 not needed
    model.eval() ## LR added Jul 10, that is the right implementation
    y_real =[]
    y_hat= []
    if shuffle: 
        random.shuffle(mbs_list)
    for i,batch in enumerate(mbs_list):
        output,label_tensor = model(batch)
        y_hat.extend(output.cpu().data.view(-1).numpy())  
        y_real.extend(label_tensor.cpu().data.view(-1).numpy())
         
    auc = roc_auc_score(y_real, y_hat)
    return auc, y_real, y_hat 

def extra_metrics(yreal,yhat,ths=0.5):
    ap_score= m.average_precision_score(yreal,yhat)
    tn, fp, fn, tp = m.confusion_matrix(yreal, (np.array(yhat)>ths)).ravel()
    class_rep_dic=m.classification_report(yreal, (np.array(yhat)>ths), output_dict=True,digits=4)
    return ap_score,tn, fp, fn, tp,class_rep_dic

def ml_evaluate(model, test_features, test_labels):
    predictions = model.predict(test_features)
    pred_prob=model.predict_proba(test_features)
    auc_p=roc_auc_score(test_labels,pred_prob[:,1])
    ap_score= m.average_precision_score(test_labels,pred_prob[:,1])
    tn, fp, fn, tp = m.confusion_matrix(test_labels, predictions).ravel()
    class_rep_dic=m.classification_report(test_labels,predictions,digits=4, output_dict=True)
    print('Model Performance')
    print('AUC = {:0.2f}%.'.format(auc_p*100))
    print('Confusion Matrix tn, fp, fn, tp:',tn, fp, fn, tp )
    print('Classification Report :',class_rep_dic)
    return auc_p,ap_score,tn, fp, fn, tp,class_rep_dic#test_labels,pred_prob[:,1]

def model_reset(bert_pt_model):
    for name,module in bert_pt_model.named_children(): ### bert, dropout, classifier
        print ('resetting ', name)
        try: module.reset_parameters()
        except:print("error")
        for name2,module2 in module.named_children():
                print ('resetting2 ', name2)
                try:module2.reset_parameters()
                except:print("error")
                for name3,module3 in module2.named_children():
                        print ('resetting3 ', name3)
                        try:module3.reset_parameters()
                        except:print("error")
                        for name4,module4 in module3.named_children():
                            print ('resetting4 ', name4)
                            try:module4.reset_parameters()
                            except:print("error")
                            for name5,module5 in module4.named_children():
                                print ('resetting5 ', name5)
                                try:module5.reset_parameters()
                                except:print("error")
                                for name6,module6 in module5.named_children():
                                    print ('resetting6 ', name6)
                                    try:module6.reset_parameters()
                                    except:print("error")
                                    for name7,module7 in module6.named_children():
                                        print ('resetting7 ', name7)
                                        try:module6.reset_parameters()
                                        except:print("error")
                                        for name8,module8 in module7.named_children():
                                            print ('resetting8 ', name8)
                                            try:module6.reset_parameters()
                                            except:print("error")