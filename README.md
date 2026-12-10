# 高校周边饮品店投资经营AI辅助决策系统
> 基于随机森林销量预测 + 蒙特卡洛多变量风险模拟

## 项目简介
本项目面向高校周边饮品店投资决策场景，利用历史销量数据训练随机森林模型，实现日销量预测；结合蒙特卡洛模拟对销量、原料成本、租金三类风险变量进行大量抽样仿真，输出投资收益分布、盈亏概率，给投资者提供量化参考。

### 组员分工
- 组员A：财务基准参数、风险分布规则、数据集制作
- 组员B：算法建模、Python程序开发、Streamlit可视化系统
- 组员C：报告撰写、PPT制作、项目统筹

## 技术栈
- 语言：Python
- 算法：随机森林回归（销量预测）、蒙特卡洛模拟（风险仿真）
- 可视化框架：Streamlit
- 数据处理：Pandas、Numpy、Scikit-learn、Matplotlib

## 文件说明
- `final_app.py`：主程序，Streamlit交互页面
- `升级版CVS.csv`：全年365条饮品店销量模拟数据集
- `.gitignore`：Python项目忽略配置

## 数据集字段
日期、是否周末、气温、是否雨天、是否节假日、季节、当日销量

## 运行方式
1. 安装依赖
```bash
pip install pandas numpy scikit-learn matplotlib streamlit
