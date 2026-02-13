import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager
import matplotlib.ticker as ticker


if __name__ == '__main__':
    plt.rcParams['font.family'] = 'Times New Roman'
    df_datas = pd.read_csv('/lichenghao/huY/orth_optimizer/submit/vits_cifar10_rmsprop_weightdecay_10bin_naodis_differential_official.csv', index_col=0)
    # data = np.random.rand(10, 10)  # 生成10x10的随机热力图数据
    # data = df_datas.to_numpy()
    data = df_datas.transpose().to_numpy()
    # 创建一个热力图
    fig, ax = plt.subplots()
    # fig.set_size_inches(6, 2)
    # heatmap = ax.imshow(data, cmap='Reds_r')
    # heatmap = ax.imshow(data, cmap='BrBG',vmin=-0.3, vmax=0.3)
    heatmap = ax.imshow(data, cmap='BrBG')
    # ax.set_xticklabels(['','','','','','','','','',''])
    # ax.set_yticklabels(['','','','','','','','','',''])
    xticks = np.linspace(-0.5, 9.5, 11)
    # yticks = np.linspace(-0.5, 4.5, 6)
    plt.xticks(xticks)
    # plt.yticks(yticks)
    
    # ax.set_yticklabels(['', 'VGG19','ResNet18', 'ResNet101', 'DenseNet121', 'Swin-T/16', 'ViT-S/16', 'ViT-B/16'])
    # ax.set_yticklabels(['', 'Res18 (lr=2e-3)', 'Res18 (lr=5e-3)', 'Res18 (lr=8e-3)', 'Res18 (lr=1e-2)', 'ViT-S (lr=2e-3)', 'ViT-S (lr=5e-3)', 'ViT-S (lr=8e-3)', 'ViT-S (lr=1e-2)'])
    # ax.set_yticklabels(['', 'Res18 (wd=0)','Res18 (wd=1e-4)', 'Res18 (wd=5e-4)', 'Res18 (wd=1e-3)', 'ViT-S (wd=0)', 'ViT-S (wd=1e-3)', 'ViT-S (wd=5e-3)', 'ViT-S (wd=1e-2)'])
    ax.set_yticklabels(['','ViT-S (wd=0)', 'ViT-S (wd=1e-3)', 'ViT-S (wd=5e-3)', 'ViT-S (wd=1e-2)'])
    # ax.set_yticklabels(['', 'ViT-S (wd=0)', 'ViT-S (wd=1e-4)', 'ViT-S (wd=1e-3)', 'ViT-S (wd=1e-2)', 'ViT-S (wd=1e-1)'])
    ax.set_xticklabels(['0','0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1.0'])
    # 为热力图增加颜色条标记
    # cbar = fig.colorbar(heatmap,fraction=0.04,pad=0.04,shrink=0.5)
    cbar = fig.colorbar(heatmap,fraction=0.04,pad=0.04,shrink=0.3)
    cbar.ax.set_ylabel('Frequency', fontsize=14)
    cbar.ax.tick_params(labelsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    # plt.show()  # 显示图形
    # ax2 = ax.twinx()
    # ax2.set_yticks(yticks)
    # ax2.tick_params(colors='white')
    # ax2.set_yticklabels(['','','','','',''])
    # ax2.grid(color='w', linestyle='-', linewidth=0.5)
    for i in [-0.5,0.5,1.5,2.5,3.5]:
        plt.axhline(y=i, color='w', linestyle='-', linewidth=3)
    ax.grid(color='w', linestyle='-', linewidth=3,axis='x')
    plt.xlabel('Polysemanticity', fontsize=16)#Differential
    fig.tight_layout()
    plt.savefig('/lichenghao/huY/orth_optimizer/submit/heatmap_vit_wd_diff.png', dpi=400, bbox_inches = 'tight')
    # df_datas = pd.read_csv('/home/hy/wsol/submit/acc_gen_ours.csv', index_col=0)
    # num=8    
    # column_name = df_datas.columns.tolist()
    # method = df_datas[column_name[0]]
    # bubble_size = df_datas[column_name[1]]
    # x = df_datas[column_name[2]]
    # y = df_datas[column_name[3]]

    # min_bubble_size = min(bubble_size)
    # max_bubble_size = max(bubble_size)
    # norm_bubble_size=[]
    # close=[]
    # for i in range(num):
    #     norm_bubble_size.append((7*(bubble_size[i]-50)/(max_bubble_size-50))**3)
    # for i in range(num):
    #     # close.append((0.003*(num-1-i)/(num-1)))
    #     close.append((0.003*(i)/(num-1)))
    
    
    # fig, ax = plt.subplots()
    # ax.scatter(x, y, c=close, s=norm_bubble_size, alpha=1,cmap='turbo')
    # for i in range(4):
    #     plt.text(x[i]-0.82*len(method[i]), y[i]-0.6*(3-i)%2, method[i],fontsize=15)#,fontsize=8
    # for i in range(4,num):
    #     plt.text(x[i]+0.65, y[i], method[i],fontsize=20)#0.7 0.52 0.65 0.7
    # plt.xlabel('Privacy 1 (↓)', fontsize=24)#(↓) Active defense
    # plt.ylabel('Privacy 2 (↓)', fontsize=24)#Unknown
    # plt.xticks(fontsize=20)
    # plt.yticks(fontsize=20)
    # # plt.xlim(53,74)
    # ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%d'))
    # ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%d'))
    # ax.grid(True)
    # fig.tight_layout()
    # plt.savefig('/home/hy/wsol/submit/acc_gen_ours.png', dpi=400, bbox_inches = 'tight')