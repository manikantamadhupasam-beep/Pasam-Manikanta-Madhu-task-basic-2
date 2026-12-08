"""Train, validate, evaluate, and export the CNN."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,f1_score,ConfusionMatrixDisplay
import keras
from pipeline import CLASSES,SEED,curate,split_rows,ImageBatches,build_model,load_image

def run(root,out,epochs=12,batch_size=32,demo=False):
    if epochs<1 or batch_size<1: raise ValueError('Positive epochs and batch size required')
    keras.utils.set_random_seed(SEED)
    if keras.backend.backend()=='torch':
        import torch
        torch.set_num_threads(2)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rows,log=curate(root); train,val,test=split_rows(rows)
    (out/'cleaning_log.json').write_text(json.dumps(log,indent=2))
    pd.DataFrame([(p,CLASSES[y],s) for s,r in [('train',train),('validation',val),('test',test)] for p,y in r],columns=['path','label','split']).to_csv(out/'splits.csv',index=False)
    tr=ImageBatches(train,batch_size,True); va=ImageBatches(val,batch_size); te=ImageBatches(test,batch_size)
    model=build_model()
    history=model.fit(tr,validation_data=va,epochs=epochs,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True)],verbose=2)
    model.save(out/'cats_dogs.keras')
    scores=np.asarray(model.predict(te,verbose=0)).reshape(-1); y=np.array([v for _,v in test]); pred=(scores>=.5).astype(int)
    report=classification_report(y,pred,labels=[0,1],target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/'classification_report.csv'); pd.DataFrame(history.history).to_csv(out/'training_history.csv',index=False)
    metrics=dict(mode='synthetic smoke test' if demo else 'photo dataset',backend=keras.backend.backend(),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro')),train=len(train),validation=len(val),test=len(test),cleaning=log)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    prefix='Synthetic demo — ' if demo else ''
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=130); plt.close()
    plt.figure(figsize=(6,4)); plt.bar(CLASSES,[sum(y==i for _,y in rows) for i in range(2)]); plt.ylabel('Images'); plt.title(prefix+'Class distribution'); save('01_class_distribution.png')
    for key,num in [('accuracy','02'),('loss','03')]:
        plt.figure(figsize=(7,4)); plt.plot(np.arange(1,len(history.history[key])+1),history.history[key],marker='o',label='Training'); plt.plot(np.arange(1,len(history.history[key])+1),history.history['val_'+key],marker='o',label='Validation'); plt.xlabel('Epoch'); plt.ylabel(key.title()); plt.title(prefix+key.title()); plt.legend(); save(num+'_'+key+'_curves.png')
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=[0,1]),display_labels=CLASSES).plot(ax=ax,colorbar=False); ax.set_title(prefix+'Confusion matrix'); save('04_confusion_matrix.png')
    plt.figure(figsize=(7,4)); x=np.arange(2)
    for j,k in enumerate(['precision','recall','f1-score']): plt.bar(x+(j-1)*.25,[report[c][k] for c in CLASSES],.25,label=k)
    plt.xticks(x,CLASSES); plt.ylim(0,1.1); plt.legend(); plt.title(prefix+'Class metrics'); save('05_class_metrics.png')
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for i,ax in enumerate(axes.flat):
        ax.imshow(load_image(test[i][0]).astype('uint8')); ax.set_title(f'True: {CLASSES[y[i]]}\nPred: {CLASSES[pred[i]]}'); ax.axis('off')
    fig.suptitle(prefix+'Held-out predictions'); save('06_prediction_examples.png')
    (out/'insights.txt').write_text(f"{metrics['mode']}; accuracy={metrics['accuracy']:.4f}; macro F1={metrics['macro_f1']:.4f}. Inspect off-diagonal confusion counts and validation loss. Synthetic results are not evidence of photo classification. Exact duplicates excluded; near duplicates or shared animals may remain in real data.")
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--data'); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=32); a=p.parse_args()
    if a.demo:
        from make_demo import generate
        generate()
    run(a.data or ('data/demo' if a.demo else 'data/PetImages'),'outputs/demo' if a.demo else 'outputs/real',a.epochs,a.batch_size,a.demo)
