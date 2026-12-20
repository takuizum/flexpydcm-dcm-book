---
title: "付録 C 記号表・R との対応・文献"
free: true
---

本文で使った記号、R のパッケージとの対応、全章の参考文献をまとめます。

## 記号表

[第 0 章](./00-introduction)の表に、各章で出てきた記号を足しました。

| 記号 | 意味 | 主な章 |
|---|---|---|
| $N$, $J$, $K$ | 受検者数、項目数、アトリビュート数 | [第 0 章](./00-introduction) |
| $i$, $j$, $k$ | 受検者、項目、アトリビュートの添え字 | [第 0 章](./00-introduction) |
| $X_{ij}$ | 受検者 $i$ の項目 $j$ への反応（0 または 1） | [第 0 章](./00-introduction) |
| $\boldsymbol{\alpha}=(\alpha_1,\dots,\alpha_K)$ | アトリビュート習得パタン（$\alpha_k=1$ が習得） | [第 0 章](./00-introduction) |
| $c=1,\dots,C$ | 潜在クラス（$C=2^K$） | [第 0 章](./00-introduction) |
| $\boldsymbol{q}_j$, $q_{jk}$ | Q 行列の第 $j$ 行と、その要素 | [第 2 章](./02-attributes-and-q-matrix) |
| $P_j(\boldsymbol{\alpha})$, $P_{jc}$ | パタン $\boldsymbol{\alpha}$（クラス $c$）の受検者が項目 $j$ に正答する確率 | [第 3 章](./03-general-form) |
| $\pi_c$ | クラス $c$ の割合（構造パラメタ） | [第 3 章](./03-general-form) |
| $\eta_{jc}$ | DINA の理想反応（要求するアトリビュートをすべて習得していれば 1） | [第 4 章](./04-dina-dino) |
| $\omega_{jc}$ | DINO の理想反応（要求するアトリビュートのどれかを習得していれば 1） | [第 4 章](./04-dina-dino) |
| $g_j$, $s_j$ | 当て推量（guessing）パラメタ、スリップ（slip）パラメタ | [第 4 章](./04-dina-dino) |
| $\delta_{j0}$, $\delta_{jk}$, $\delta_{jkk'}$ | G-DINA の切片、主効果、交互作用 | [第 5 章](./05-gdina-link) |
| $M_2$, RMSEA2, SRMSR | 限定情報の適合度統計量と、近似の良さの指標 | [第 12 章](./12-model-fit) |
| $\lambda_k$, $\lambda_{kk'}$ | 対数線形モデルの主効果と 2 次の交互作用 | [第 15 章](./15-structural-models) |
| $\theta$, $a_k$, $d_k$ | 高次モデルの連続的な能力、アトリビュート $k$ の傾きと切片 | [第 15 章](./15-structural-models) |

## R のパッケージとの対応

R の GDINA パッケージ、CDM パッケージ、NPCDTools パッケージで同じことをするときの対応です。同じ量を計算していても、既定の設定や自由度の数え方が違うことがあります（たとえば $M_2$ の自由度。[第 12 章](./12-model-fit)）。

| やること | flexpydcm | R |
|---|---|---|
| モデルの推定 | `fx.fit(fx.Model.uniform(...), y)` | `GDINA::GDINA()` |
| 測定モデルの指定 | `fx.DINA()`、`fx.DINO()`、`fx.ACDM()`、`fx.LLM()`、`fx.RRUM()`、`fx.GDINA()` | `GDINA()` の `model =` |
| 構造モデルの指定 | `.with_latent(fx.Saturated())` など | `GDINA()` の `att.dist =` |
| アトリビュートの階層 | `.with_hierarchy([...])` | `GDINA()` の `att.str =` |
| 多母集団 | `.with_groups(...)`、`fx.fit(..., group=)` | `GDINA()` の `group =` |
| 多値項目（系列モデル） | `fx.Model.sequential(...)` | `GDINA()` の `sequential = TRUE` |
| 多肢選択の選択肢（MC-DINA） | `fx.Model.mc_dina(...)` | `CDM::mcdina()` |
| テスト全体の適合度 | `.m2(y)` | `GDINA::modelfit()` |
| 項目と項目ペアの適合度 | `.item_fit(y)`、`.item_pair_fit(y)` | `GDINA::itemfit()` |
| 個人適合度 | `.person_fit(y)` | `CDM::personfit.appropriateness()` |
| 項目ごとのモデル比較（Wald 検定） | `.item_model_tests(y)` | `GDINA::modelcomp()` |
| 尤度比検定 | `fx.lr_test(restricted, full)` | `anova()` |
| 受検者の分類 | `.score(y, method="EAP")` など | `GDINA::personparm()` |
| 分類の正確さと一貫性 | `.classification_accuracy(y)` | `GDINA::CA()` |
| Q 行列の検証 | `.validate_q_matrix(y)` | `GDINA::Qval()` |
| DIF | `.dif(y, group=)` | `GDINA::dif()` |
| 正答確率の下限と上限 | `probability_bound` | `GDINA()` の `lower.p`・`upper.p` |
| ノンパラメトリックな分類 | `fx.classify(y, q_matrix=, method=fx.NPC())`、`method=fx.GNPC()` | `NPCDTools::NPC()`、`GNPC()` |

本書では対応を確かめていませんが、変分ベイズ（[第 9 章](./09-variational-bayes)）、Q 行列の推定（[第 13 章](./13-q-matrix-validation)）、縦断データ（[第 17 章](./17-beyond)）は、R でも別のパッケージで扱われています。

## 本文で使った flexpydcm の関数

| 関数・メソッド | 主な章 |
|---|---|
| `fx.Model.uniform`、`fx.fit`、`fx.EM` | [第 1 章](./01-from-irt-to-dcm)から |
| `fx.check_identifiability` | 第 2、4、10、14、16 章 |
| `fx.simulate` | 第 4、8、9、10、12、13、17 章 |
| `fx.fit(..., se=...)` | 第 8、11、13 章 |
| `fx.Model.from_items` | 第 6、11 章 |
| `fx.VB`、`fx.BetaPrior`、`fx.DirichletPrior` | [第 9 章](./09-variational-bayes) |
| `.score`、`.classification_accuracy` | [第 10 章](./10-scoring) |
| `fx.lr_test`、`.item_model_tests` | [第 11 章](./11-model-comparison) |
| `.m2`、`.item_fit`、`.item_pair_fit`、`.person_fit` | [第 12 章](./12-model-fit) |
| `.validate_q_matrix`、`fx.estimate_q_matrix`、`fx.align_q_matrix` | [第 13 章](./13-q-matrix-validation) |
| `.with_latent`、`.with_hierarchy` | 第 15、16 章 |
| `.with_groups`、`.free_across_groups`、`.dif`、`fx.Model.longitudinal`、`fx.Model.sequential`、`fx.classify` | [第 17 章](./17-beyond) |

## 参考文献

各章の参考文献をまとめ、重複を除きました。括弧の中は、その文献を挙げた章です。

- Aşiret, S., & Ömür Sünbül, S. (2026). Evaluating ChatGPT-4o's performance in construction of Q-matrix for a cognitive diagnostic assessment. *Humanities and Social Sciences Communications*. https://doi.org/10.1057/s41599-026-09817-x（[第 14 章](./14-llm-q-matrix)）
- Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *Journal of the American Statistical Association*, 112(518), 859–877.（[第 9 章](./09-variational-bayes)）
- Chen, H., & Chen, J. (2016). Exploring reading comprehension skill relationships through the G-DINA model. *Educational Psychology*, 36(6), 1049–1064.（[第 0 章](./00-introduction)、[第 1 章](./01-from-irt-to-dcm)、[第 2 章](./02-attributes-and-q-matrix)、[第 13 章](./13-q-matrix-validation)、[第 16 章](./16-pisa-walkthrough)、[第 17 章](./17-beyond)、[付録 B](./91-data)）
- Chen, J., & de la Torre, J. (2014). A procedure for diagnostically modeling extant large-scale assessment data: The case of the Programme for International Student Assessment in reading. *Psychology*, 5(18), 1967–1978.（[付録 B](./91-data)）
- Chen, J., de la Torre, J., & Zhang, Z. (2013). Relative and absolute fit evaluation in cognitive diagnosis modeling. *Journal of Educational Measurement*, 50(2), 123–140.（[第 12 章](./12-model-fit)）
- Chen, X., Zhang, J., Zhou, T., & Zhang, F. (2025). LLM-CDM: A large language model enhanced cognitive diagnosis for intelligent education. *IEEE Access*. https://doi.org/10.1109/ACCESS.2025.3549309（[第 14 章](./14-llm-q-matrix)）
- Chen, Y., Liu, J., Xu, G., & Ying, Z. (2015). Statistical analysis of Q-matrix based diagnostic classification models. *Journal of the American Statistical Association*, 110(510), 850–866.（[第 13 章](./13-q-matrix-validation)）
- Chiu, C.-Y., & Douglas, J. (2013). A nonparametric approach to cognitive diagnosis by proximity to ideal response patterns. *Journal of Classification*, 30(2), 225–250. https://doi.org/10.1007/s00357-013-9132-9（[第 17 章](./17-beyond)）
- Cui, Y., & Li, J. (2015). Evaluating person fit for cognitive diagnostic assessment. *Applied Psychological Measurement*, 39(3), 223–238.（[第 12 章](./12-model-fit)）
- Cui, Y., Gierl, M. J., & Chang, H.-H. (2012). Estimating classification consistency and accuracy for cognitive diagnostic assessment. *Journal of Educational Measurement*, 49(1), 19–38.（[第 10 章](./10-scoring)）
- de la Torre, J. (2009). A cognitive diagnosis model for cognitively based multiple-choice options. *Applied Psychological Measurement*, 33(3), 163–183. https://doi.org/10.1177/0146621608320523（[第 17 章](./17-beyond)）
- de la Torre, J. (2009). DINA model and parameter estimation: A didactic. *Journal of Educational and Behavioral Statistics*, 34(1), 115–130.（[第 4 章](./04-dina-dino)、[第 7 章](./07-em-by-hand)）
- de la Torre, J. (2011). The generalized DINA model framework. *Psychometrika*, 76(2), 179–199.（[第 0 章](./00-introduction)、[第 5 章](./05-gdina-link)、[第 6 章](./06-reduced-models)、[第 9 章](./09-variational-bayes)）
- de la Torre, J., & Chiu, C.-Y. (2016). A general method of empirical Q-matrix validation. *Psychometrika*, 81(2), 253–273.（[第 13 章](./13-q-matrix-validation)）
- de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive diagnosis. *Psychometrika*, 69(3), 333–353. https://doi.org/10.1007/BF02295640（[第 2 章](./02-attributes-and-q-matrix)、[第 14 章](./14-llm-q-matrix)、[第 15 章](./15-structural-models)、[付録 B](./91-data)）
- de la Torre, J., & Lee, Y.-S. (2013). Evaluating the Wald test for item-level comparison of saturated and reduced models in cognitive diagnosis. *Journal of Educational Measurement*, 50(4), 355–373.（[第 11 章](./11-model-comparison)）
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B*, 39(1), 1–22.（[第 7 章](./07-em-by-hand)）
- Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement with polychotomous item response models and standardized indices. *British Journal of Mathematical and Statistical Psychology*, 38(1), 67–86.（[第 12 章](./12-model-fit)）
- Du, W., Shen, J., & Ma, X. (2026). Applying GenAI to optimize Q-matrix construction for cognitive diagnostic assessment in EFL reading. *Journal of Intelligence*, 14(5), 79. https://doi.org/10.3390/jintelligence14050079（[第 14 章](./14-llm-q-matrix)）
- Fan, K., Bialo, J. A., & Li, H. (2026). The use of AI tools to develop and validate Q-matrices. arXiv:2602.08796. https://doi.org/10.48550/arXiv.2602.08796（[第 14 章](./14-llm-q-matrix)）
- Galindo Garre, F., & Vermunt, J. K. (2006). Avoiding boundary estimates in latent class analysis by Bayesian posterior mode estimation. *Behaviormetrika*, 33(1), 43–59.（[第 7 章](./07-em-by-hand)）
- Gu, Y., & Xu, G. (2021). Sufficient and necessary conditions for the identifiability of the Q-matrix. *Statistica Sinica*, 31(1), 449–472.（[第 2 章](./02-attributes-and-q-matrix)）
- Hansen, M., Cai, L., Monroe, S., & Li, Z. (2016). Limited-information goodness-of-fit testing of diagnostic classification item response models. *British Journal of Mathematical and Statistical Psychology*, 69(3), 225–252.（[第 12 章](./12-model-fit)）
- Hartz, S. M. (2002). *A Bayesian framework for the unified model for assessing cognitive abilities: Blending theory with practicality* (Doctoral dissertation). University of Illinois at Urbana-Champaign.（[第 6 章](./06-reduced-models)）
- Henson, R. A., Templin, J. L., & Willse, J. T. (2009). Defining a family of cognitive diagnosis models using log-linear models with latent variables. *Psychometrika*, 74(2), 191–210.（[第 5 章](./05-gdina-link)）
- Hou, L., de la Torre, J., & Nandakumar, R. (2014). Differential item functioning assessment in cognitive diagnostic modeling: Application of the Wald test to investigate DIF in the DINA model. *Journal of Educational Measurement*, 51(1), 98–125. https://doi.org/10.1111/jedm.12036（[第 17 章](./17-beyond)）
- Junker, B. W., & Sijtsma, K. (2001). Cognitive assessment models with few assumptions, and connections with nonparametric item response theory. *Applied Psychological Measurement*, 25(3), 258–272.（[第 4 章](./04-dina-dino)）
- Leighton, J. P., Gierl, M. J., & Hunka, S. M. (2004). The attribute hierarchy method for cognitive assessment: A variation on Tatsuoka's rule-space approach. *Journal of Educational Measurement*, 41(3), 205–237. https://doi.org/10.1111/j.1745-3984.2004.tb01163.x（[第 15 章](./15-structural-models)）
- Li, F., Cohen, A., Bottge, B., & Templin, J. (2016). A latent transition analysis model for assessing change in cognitive skills. *Educational and Psychological Measurement*, 76(2), 181–204. https://doi.org/10.1177/0013164415588946（[第 17 章](./17-beyond)）
- Li, H., & Suen, H. K. (2013). Constructing and validating a Q-matrix for cognitive diagnostic analyses of a reading test. *Educational Assessment*. https://doi.org/10.1080/10627197.2013.761522（[第 14 章](./14-llm-q-matrix)）
- Liu, J., Xu, Z., & Gu, Y. (2026). Scalable text-embedding-informed cognitive diagnosis of large language models. arXiv:2603.14676. https://doi.org/10.48550/arXiv.2603.14676（[第 14 章](./14-llm-q-matrix)、[第 17 章](./17-beyond)）
- Liu, Y., Douglas, J. A., & Henson, R. A. (2009). Testing person fit in cognitive diagnosis. *Applied Psychological Measurement*, 33(8), 579–598.（[第 12 章](./12-model-fit)）
- Liu, Y., Tian, W., & Xin, T. (2016). An application of $M_2$ statistic to evaluate the fit of cognitive diagnostic models. *Journal of Educational and Behavioral Statistics*, 41(1), 3–26.（[第 12 章](./12-model-fit)）
- Lopes, A. M., & Netto, J. F. (2026). Large language models for learning technologies: Structural and functional evaluation of automated Q-matrix generation for educational assessment. *IEEE Access*. https://doi.org/10.1109/ACCESS.2026.3683811（[第 14 章](./14-llm-q-matrix)）
- Ma, W., & de la Torre, J. (2016). A sequential cognitive diagnosis model for polytomous responses. *British Journal of Mathematical and Statistical Psychology*, 69(3), 253–275. https://doi.org/10.1111/bmsp.12070（[第 17 章](./17-beyond)）
- Ma, W., & de la Torre, J. (2020). An empirical Q-matrix validation method for the sequential generalized DINA model. *British Journal of Mathematical and Statistical Psychology*, 73(1), 142–163. https://doi.org/10.1111/bmsp.12156（[第 13 章](./13-q-matrix-validation)）
- Ma, W., & Jiang, Z. (2021). Estimating cognitive diagnosis models in small samples: Bayes modal estimation and monotonic constraints. *Applied Psychological Measurement*, 45(2), 95–111. https://doi.org/10.1177/0146621620977681（[第 6 章](./06-reduced-models)、[第 7 章](./07-em-by-hand)）
- Ma, W., Iaconangelo, C., & de la Torre, J. (2016). Model similarity, model selection, and attribute classification. *Applied Psychological Measurement*, 40(3), 200–217.（[第 11 章](./11-model-comparison)）
- Madison, M. J., & Bradshaw, L. P. (2015). The effects of Q-matrix design on classification accuracy in the log-linear cognitive diagnosis model. *Educational and Psychological Measurement*, 75(3), 491–511. https://doi.org/10.1177/0013164414539162（[第 1 章](./01-from-irt-to-dcm)）
- Madison, M. J., & Bradshaw, L. P. (2018). Assessing growth in a diagnostic classification model framework. *Psychometrika*, 83(4), 963–990. https://doi.org/10.1007/s11336-018-9638-5（[第 17 章](./17-beyond)）
- Maris, E. (1999). Estimating multiple classification latent class models. *Psychometrika*, 64(2), 187–212.（[第 6 章](./06-reduced-models)、[第 7 章](./07-em-by-hand)）
- Maydeu-Olivares, A. (2013). Goodness-of-fit assessment of item response theory models. *Measurement: Interdisciplinary Research and Perspectives*, 11(3), 71–101.（[第 12 章](./12-model-fit)）
- Maydeu-Olivares, A., & Joe, H. (2005). Limited- and full-information estimation and goodness-of-fit testing in $2^n$ contingency tables: A unified framework. *Journal of the American Statistical Association*, 100(471), 1009–1020.（[第 12 章](./12-model-fit)）
- Maydeu-Olivares, A., & Joe, H. (2006). Limited information goodness-of-fit testing in multidimensional contingency tables. *Psychometrika*, 71(4), 713–732.（[第 12 章](./12-model-fit)）
- Nájera, P., Sorrel, M. A., de la Torre, J., & Abad, F. J. (2021). Balancing fit and parsimony to improve Q-matrix validation. *British Journal of Mathematical and Statistical Psychology*, 74(S1), 110–130. https://doi.org/10.1111/bmsp.12228（[第 13 章](./13-q-matrix-validation)）
- Oka, M., & Okada, K. (2021). Assessing the performance of diagnostic classification models in small sample contexts with different estimation methods. arXiv:2104.10975.（[第 7 章](./07-em-by-hand)）
- Oka, M., & Okada, K. (2023). Scalable Bayesian approach for the DINA Q-matrix estimation combining stochastic optimization and variational inference. *Psychometrika*, 88(1), 302–331. https://doi.org/10.1007/s11336-022-09884-4（[第 13 章](./13-q-matrix-validation)）
- Philipp, M., Strobl, C., de la Torre, J., & Zeileis, A. (2018). On the estimation of standard errors in cognitive diagnosis models. *Journal of Educational and Behavioral Statistics*, 43(1), 88–115.（[第 7 章](./07-em-by-hand)）
- Rupp, A. A., Templin, J., & Henson, R. A. (2010). *Diagnostic measurement: Theory, methods, and applications*. Guilford Press.（[第 1 章](./01-from-irt-to-dcm)）
- Sessoms, J., & Henson, R. A. (2018). Applications of diagnostic classification models: A literature review and critical commentary. *Measurement: Interdisciplinary Research and Perspectives*, 16(1), 1–17. https://doi.org/10.1080/15366367.2018.1435104（[第 1 章](./01-from-irt-to-dcm)）
- Sorrel, M. A., Abad, F. J., Olea, J., de la Torre, J., & Barrada, J. R. (2017). Inferential item-fit evaluation in cognitive diagnosis modeling. *Applied Psychological Measurement*, 41(8), 614–631.（[第 11 章](./11-model-comparison)）
- Tatsuoka, K. K. (1983). Rule space: An approach for dealing with misconceptions based on item response theory. *Journal of Educational Measurement*, 20(4), 345–354.（[第 2 章](./02-attributes-and-q-matrix)）
- Tatsuoka, K. K. (1984). *Analysis of errors in fraction addition and subtraction problems* (Final report for NIE-G-81-0002). University of Illinois.（[第 2 章](./02-attributes-and-q-matrix)、[第 14 章](./14-llm-q-matrix)、[付録 B](./91-data)）
- Templin, J. L., & Henson, R. A. (2006). Measurement of psychological disorders using cognitive diagnosis models. *Psychological Methods*, 11(3), 287–305.（[第 4 章](./04-dina-dino)）
- Templin, J., & Bradshaw, L. (2014). Hierarchical diagnostic classification models: A family of models for estimating and testing attribute hierarchies. *Psychometrika*, 79(2), 317–339. https://doi.org/10.1007/s11336-013-9362-0（[第 15 章](./15-structural-models)、[第 16 章](./16-pisa-walkthrough)）
- Templin, J., & Hoffman, L. (2013). Obtaining diagnostic classification model estimates using Mplus. *Educational Measurement: Issues and Practice*, 32(2), 37–50. https://doi.org/10.1111/emip.12010（[第 16 章](./16-pisa-walkthrough)、[付録 B](./91-data)）
- Vermunt, J. K., & Magidson, J. (2005). *Latent GOLD 4.0 user's guide*. Statistical Innovations.（[第 7 章](./07-em-by-hand)）
- von Davier, M. (2008). A general diagnostic model applied to language testing data. *British Journal of Mathematical and Statistical Psychology*, 61(2), 287–307. https://doi.org/10.1348/000711007X193957（[第 17 章](./17-beyond)）
- Wang, W., Song, L., & Ding, S. (2018). An exploratory discrete factor loading method for Q-matrix specification in cognitive diagnostic models. In *Quantitative Psychology* (pp. 351–362). Springer. https://doi.org/10.1007/978-3-319-77249-3_29（[第 13 章](./13-q-matrix-validation)）
- Wang, W., Song, L., Chen, P., Meng, Y., & Ding, S. (2015). Attribute-level and pattern-level classification consistency and accuracy indices for cognitive diagnostic assessment. *Journal of Educational Measurement*, 52(4), 457–476.（[第 10 章](./10-scoring)）
- Xu, X., & von Davier, M. (2008). Fitting the structured general diagnostic model to NAEP data. *ETS Research Report Series*. https://doi.org/10.1002/j.2333-8504.2008.tb02113.x（[第 15 章](./15-structural-models)）
- Xue, K., & Appleton, J. J. (2026). Evaluating general-purpose multimodal AI for Q-matrix generation from math items: A cognitive diagnostic modeling exploration. *Journal of Educational Measurement*. https://doi.org/10.1111/jedm.70028（[第 14 章](./14-llm-q-matrix)）
- Yamaguchi, K., & Okada, K. (2020a). Variational Bayes inference for the DINA model. *Journal of Educational and Behavioral Statistics*, 45(5), 569–597. https://doi.org/10.3102/1076998620911934（[第 9 章](./09-variational-bayes)）
- Yamaguchi, K., & Okada, K. (2020b). Variational Bayes inference algorithm for the saturated diagnostic classification model. *Psychometrika*, 85(4), 973–995. https://doi.org/10.1007/s11336-020-09739-w（[第 0 章](./00-introduction)、[第 9 章](./09-variational-bayes)）
- Zhang, J., Jin, Z., & Xue, M. (2026). Reasoning-trace analysis using large language models for interpretable Q-matrix construction. arXiv:2611.26422. https://doi.org/10.48550/arXiv.2611.26422（[第 14 章](./14-llm-q-matrix)）
- 佐宗駿・岡元紀・宇佐美慧 (2024). 小サンプルサイズ下での認知診断モデルの推定精度の検討——モデルの誤設定の影響と推定法の違いに着目して——. 統計数理, 72(1), 121–146.（[第 0 章](./00-introduction)、[第 9 章](./09-variational-bayes)、[第 17 章](./17-beyond)）
- 山口一大 (2024). 近年の診断分類モデルの推定法の展開. 統計数理, 72(1), 93–119.（[第 0 章](./00-introduction)、[第 17 章](./17-beyond)）
