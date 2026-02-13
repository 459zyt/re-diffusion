import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.font_manager import FontProperties, fontManager

if __name__ == '__main__':
    group_num=3
    # 假设我们有以下数据
    # group1 = [0.516452495,0.625406733,0.650941583,0.443760695,0.424727478,0.434085612]  # 第一组数据，两个数值
    # group2 = [0.080373991,0.249635612,0.285146154,0.408696178,0.455946421,0.441516757]  # 第二组数据，两个数值
    # group1 = [38.5,49.5,51.7,56.0,57.0]  # 第一组数据，两个数值
    # group1 = [11.7,17.9,33.3,68.9,99.9]  # 第一组数据，两个数值
    group1 = [8.0,9.8,14.9,31.2,70.9]  # 第一组数据，两个数值
    groupn = [[0.2374949496,0.2525252524,0.3406666667,0.4503434343,0.4960000001],
              [0.2494747474,0.2906666668,0.3689090908,0.4621616162,0.5063434343]]  # 第二组数据，两个数值
    groupn = [[0.92,0.83,0.69,0.51,0.32],
              [0.2494747474,0.2906666668,0.3689090908,0.4621616162,0.5063434343]]
    groupn = [[0.97,0.91,0.81,0.66,0.43],
              [0.2494747474,0.2906666668,0.3689090908,0.4621616162,0.5063434343]]
    labeln = ['(SGD)', '(Ours)']
    
    # 设置x轴的标签和位置
    x = np.arange(2)  # x轴有两个位置，对应每组内的两个数据点
    bar_width = 0.4  # 条形的宽度
    
    # 计算每组条形图的x轴位置，以便它们分组显示
    r1 = np.arange(len(group1)) * group_num  # 第一组条形的x轴位置
    # 绘制条形图
    fig, ax = plt.subplots()
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    ax2 = ax.twinx()
    # bars1 = ax.bar(r1, group1, bar_width,color='gray')#, color='b' , label='Before reducing (SGD)'
    line1 = ax.plot(r1, group1, ls='-', marker='.',color='gray',label='Adversarial Transferability')

    markers = ['x','^']
    # labels = ['NAO in Fig.1b (benign input)']
    labels = ['NAO (adv. input)']
    # labels = ['NAO in Fig.4c (benign input)','NAO in Fig.4d (adv. input)']
    for i in range(group_num-2):
        # rn = [x + bar_width*(i+1) for x in r1]  # 第二组（不同颜色）条形的x轴位置，稍微偏移以分组
        # barsn = ax2.bar(rn, groupn[i], bar_width)#, color='g' , label= 'After reducing '+labeln[i]
        linen = ax2.plot(r1, groupn[i], ls='--', marker=markers[i],label=labels[i])
    
    # 添加一些文本以标注条形图
    ax.set_xlabel('Noise Intensity', fontsize=14)#Model
    ax.set_ylabel('Adversarial Transferability', fontsize=14)
    ax2.set_ylabel('Mean of NAO', fontsize=14)# Mean of NAO
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.rcParams['xtick.labelsize'] = 15
    # ax.set_title('Grouped Bar Chart')
    ax.set_ylim(0,100)# 30,60
    ax2.set_ylim(0.2,1)#0.2,0.52
    ax.set_xticks([r + 0.5*bar_width for r in r1])  # 设置x轴刻度以居中显示条
    # ax.set_xticklabels(['IncV3', 'Res18', 'Dense121', 'ViT-S', 'ViT-B'])  # 设置x轴标签
    ax.set_xticklabels(['4', '8', '16', '32', '64'])  # 设置x轴标签
    # ax.legend(fontsize=15, loc='lower right')
    
    # 合并图例
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1+labels2, 
          loc='lower right', 
        #   bbox_to_anchor=(0.5, -0.15),
          ncol=1)
    fig.set_size_inches(6, 3)
    # 显示图表
    plt.tight_layout()

    plt.savefig('/lichenghao/huY/adapoly_optimizer/submit/longtail_bin_chartv2.png', dpi=400, bbox_inches = 'tight')