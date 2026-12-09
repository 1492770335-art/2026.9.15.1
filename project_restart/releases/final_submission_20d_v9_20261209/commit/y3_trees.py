"""Tabular inputs and vectorized inference for a symmetric-tree Y3 residual."""
import numpy as np


def inputs(fields, event, prediction, projectors):
    from .stock_response import signals
    stock = signals(fields,event,projectors)
    # Columns 3:103 are the current 100 transformed competition fields.
    # Past changes, peer forecasts and the opening panel follow them.
    market = prediction.mean(axis=-2,keepdims=True)
    return np.concatenate((fields,stock,prediction,prediction-market),axis=-1).astype(np.float32)


def predict(tables, values):
    features, borders, leaves, scale, bias = tables
    index = np.zeros((len(values),len(leaves)),dtype=np.int32)
    for depth in range(features.shape[1]):
        index |= (values[:,features[:,depth]] > borders[:,depth]).astype(np.int32) << depth
    return (np.sum(leaves[np.arange(len(leaves)),index],axis=1)*scale+bias).astype(np.float32)
