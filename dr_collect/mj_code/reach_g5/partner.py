from batch import ATT,batch,read
from regression import manifest
if __name__=='__main__':
    batch([(s,105,12,'partner') for s in manifest() if read(ATT/s/'outcome.json')['skus']==[8,16]],'paired',18)

