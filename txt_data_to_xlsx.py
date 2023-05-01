
import numpy as np 
from utils.data_utils import save_dataset
CAPACITIES = {
        8:20,  
        12:20,
        16:20,
        20:20.,
        24:20,
        28:20,
        50:20,
        100: 20.
    }

def run():
    file_dir = '../data_txt/'
    j = 10
    liste = []
    output = []

    infra = [[1000/3000,500/3000],[1000/3000,2500/3000],[2000/3000,500/3000]]

    for j in range(26,28,2): # (8,28,2)
        for i in range(1,200):
            filename = file_dir+'s_'+str(j)+'_'+str(i)+'.txt'
            f = open(filename,'r')
            lines = f.readlines()
            liste = []
            for line in lines:
                data = line.strip().split(',')
                new_data = [float(x)/3000 for x in data]  
                liste.append(new_data)

            output.append((infra, liste, np.zeros((j), dtype=int).tolist(), 20))

        print(output[0])
        save_dataset(output, 'data/vrp/dataset_'+str(j)+'_capteurs.pkl')


if __name__ == '__main__':
    run()