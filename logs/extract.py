import os
import re
import pandas as pd

def extract_kanbisst_results(log_folder):
    """
    从指定文件夹的日志文件中提取 KANBiSST 模型的实验结果
    
    参数:
        log_folder: 日志文件所在的文件夹路径
    
    返回:
        包含数据集、预测步长、MSE、MAE 的 DataFrame
    """
    results = []
    
    # 匹配数据集名称、预测步长和指标数值
    dataset_re = re.compile(r'data=\'(ETTh1|ETTh2|ETTm1|ETTm2)\'')
    pred_len_re = re.compile(r'pred_len=(\d+)')
    # 精准匹配测试输出行
    metric_re = re.compile(r'mse:([0-9.]+),\s*mae:([0-9.]+)')

    # 检查文件夹是否存在
    if not os.path.exists(log_folder):
        print(f"错误：文件夹 {log_folder} 不存在！")
        return pd.DataFrame()
    
    for filename in os.listdir(log_folder):
        filepath = os.path.join(log_folder, filename)
        if not os.path.isfile(filepath):
            continue
            
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
                # 提取基础配置
                ds_match = dataset_re.search(content)
                pl_match = pred_len_re.search(content)
                
                if ds_match and pl_match:
                    dataset = ds_match.group(1)
                    pred_len = int(pl_match.group(1))
                    
                    # 寻找最后一次 testing 出现后的指标
                    test_segments = content.split('>>>>>>>testing')
                    if len(test_segments) > 1:
                        last_test_log = test_segments[-1]
                        metrics = metric_re.search(last_test_log)
                        
                        if metrics:
                            results.append({
                                'Dataset': dataset,
                                'Pred_Len': pred_len,
                                'MSE': round(float(metrics.group(1)), 4),
                                'MAE': round(float(metrics.group(2)), 4)
                            })
        except Exception as e:
            print(f"处理文件 {filename} 时出错：{e}")
            continue

    # 转换为 DataFrame 并排序
    df = pd.DataFrame(results)
    if not df.empty:
        # 根据数据集(ETTh1->m2)和预测步长(96->720)升序排列
        df = df.sort_values(by=['Dataset', 'Pred_Len']).reset_index(drop=True)
    
    # 输出 Markdown 表格
    print("\n### KANBiSST 最终实验结果汇总")
    print(df.to_markdown(index=False))
    return df

def main():
    """
    主函数：程序的入口点
    """
    # 定义日志文件夹路径（你可以根据实际情况修改）
    log_folder_path = '/home/gzx/SST/logs/Forecasting_BiMambaSST'
    
    # 调用提取函数
    results_df = extract_kanbisst_results(log_folder_path)
    
    # 可选：将结果保存为 CSV 文件，方便后续分析
    if not results_df.empty:
        results_df.to_csv('bimambasst_results.csv', index=False)
        print("\n✅ 结果已保存到 kanbisst_results.csv 文件中")

# 程序入口
if __name__ == "__main__":
    main()