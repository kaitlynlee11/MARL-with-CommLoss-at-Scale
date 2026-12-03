"""Assemble a self-contained review manuscript from retained authored summaries."""
from pathlib import Path
import hashlib
import re

ROOT=Path(__file__).resolve().parents[1]
DOCS=ROOT/'docs/result-discussion'
OUT=DOCS/'navigation-communication-paper.tex'
MAP={'\u2212':'-','\u2013':'--','\u2014':'---','\u2019':"'",'\u2018':"'",'\u201c':'``','\u201d':"''",
     '\u00d7':r'\(\times\)','\u00b2':r'\(^{2}\)','\u209c':r'\(_t\)','\u2096':r'\(_k\)',
     '\u03a6':r'\(\Phi\)','\u03bb':r'\(\lambda\)','\u03c1':r'\(\rho\)','\u2080':r'\(_0\)',
     '\u207b':'-','\u2075':'5','\u00b1':r'\(\pm\)'}

def inline(s):
    tokens={}
    def keep(v):
        key=f'ZZTOKEN{len(tokens)}ZZ';tokens[key]=v;return key
    s=re.sub(r'`([^`]+)`',lambda m:keep(r'\texttt{'+m[1].replace('_',r'\_').replace('%',r'\%')+'}'),s)
    s=re.sub(r'\*\*(.*?)\*\*',lambda m:keep(r'\textbf{'+inline(m[1])+'}'),s)
    s=s.replace('10\u207b\u2075',keep(r'\(10^{-5}\)'))
    for a,b in MAP.items():s=s.replace(a,keep(b))
    s=s.replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
    for k,v in tokens.items():s=s.replace(k,v)
    return s

EQUATIONS=[r'''\begin{equation}
r^{\mathrm{task}}_t=-\tfrac12D_t-C_t/N,\qquad
R^{\mathrm{task}}=\sum_{t=1}^{100}r^{\mathrm{task}}_t.
\label{eq:task}\end{equation}''',r'''\begin{equation}\begin{split}
r^{\mathrm{base}}_t={}&r^{\mathrm{task}}_t+K_t+bS_t\\
&+5[0.99\Phi(s_{t+1})-\Phi(s_t)].
\end{split}\label{eq:base}\end{equation}''',r'''\begin{equation}\begin{split}
r^{\mathrm{adapt}}_t={}&K_t+10S_t-5C_t-(0.05+\lambda_k)A_t\\
&-0.01(1-S_t)-0.5D_t(1-S_t).
\end{split}\label{eq:adaptive}\end{equation}''',r'''\begin{align}
\lambda_{k+1}&=\max\{0,\lambda_k+0.02(\rho_k-0.18)\},\\
\rho_k&=\frac{\text{rollout attempted packets}}{6\times64\times100},\qquad\lambda_0=0.
\label{eq:dual}\end{align}''']
CAPTIONS=[
'Baseline optimization settings. Step budgets are additional world steps in each phase.',
'Descriptive actor-parameter statistics across 15 selected checkpoints per policy. Signed means exclude biases; SD is over seed-level means. No averaged actor was evaluated.',
'Training reward coefficients. Penalty entries are positive magnitudes; baseline phases use different full-coverage bonuses.',
'Three-agent baseline performance: 500 held-out episodes per seed and 15 seeds per policy. Intervals are 95\\% seed-bootstrap intervals.',
'Success under packet loss on the original 200-scenario cohort. No-communication entries reuse verified loss-invariant reference outcomes.',
'Frozen three-agent policy transfer to larger teams: 200 scenarios per seed and 15 seeds per policy. Collision rate is the fraction of steps with any collision.']
table_count=0
equation_count=0

def convert(md):
    global table_count,equation_count
    lines=md.splitlines();parts=[];i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith('# '):i+=1;continue
        if line.startswith('```'):
            j=i+1
            while j<len(lines) and not lines[j].startswith('```'):j+=1
            if line=='```text':parts.append(EQUATIONS[equation_count]);equation_count+=1
            i=j+1;continue
        if line.startswith('## '):
            heading=re.sub(r'^\d+\.\s*','',line[3:]).replace('Appendix: ','')
            parts.append('\\subsection{'+inline(heading)+'}');i+=1;continue
        if line.startswith('### '):parts.append('\\subsubsection{'+inline(line[4:])+'}');i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                cells=[v.strip() for v in lines[i].strip('|').split('|')]
                if not all(re.match(r'^:?-+:?$',v) for v in cells):rows.append(cells)
                i+=1
            body='\n'.join(' & '.join(inline(v) for v in row)+r' \\' + ('\n\\midrule' if n==0 else '') for n,row in enumerate(rows))
            align='l'+'r'*(len(rows[0])-1)
            if table_count in (1,3):
                short={'Full communication':'Full','Fixed five-step communication':'Fixed-5',
                       'Original no communication':'None','Adaptive communication':'Adaptive',
                       'Warm-start no communication':'Warm none','Fixed five-step communication':'Fixed-5',
                       'No communication':'None'}
                rows=[[short.get(v,v) for v in row] for row in rows]
                if table_count==1:rows[0]=['Policy','Actor parameters','Signed weight mean '+chr(177)+' seed SD','Mean absolute weight','Mean bias']
                else:rows[0]=['Policy','Success [95% CI]','Coverage','Return','Collision steps','Packets']
                body='\n'.join(' & '.join(inline(v) for v in row)+r' \\' + ('\n\\midrule' if n==0 else '') for n,row in enumerate(rows))
            if table_count==2:
                align=r'>{\raggedright\arraybackslash}p{.24\textwidth}'+r'>{\raggedright\arraybackslash}p{.23\textwidth}'*3
            parts.append(r'\begin{table*}[t]'+'\n'+r'\centering\small\setlength{\tabcolsep}{4pt}'+'\n'+r'\caption{'+CAPTIONS[table_count]+'}\n'+r'\label{tab:'+str(table_count+1)+'}\n'+r'\resizebox{\textwidth}{!}{\begin{tabular}{'+align+'}\n'+r'\toprule'+'\n'+body+'\n'+r'\bottomrule\end{tabular}}'+'\n'+r'\end{table*}')
            table_count+=1;continue
        if not line.strip():parts.append('');i+=1;continue
        if line.startswith('Full-precision parameter statistics,'):
            parts.append(r'Full-precision parameter statistics, coefficient metadata, and checkpoint hashes are archived with the source repository~\cite{code}.');i+=1;continue
        if line.startswith('This methods summary uses'):i+=1;continue
        line=re.sub(r'\s*\[[^\]]+\]\([^)]+\)[.;]?','',line)
        line=line.replace('This discussion draws only on the six specified reports outside `docs/exploratory-results`.','Only the retained experimental protocols are considered; exploratory variants are excluded.')
        line=line.replace('The newer general reward description in `docs/task-return.md` does not replace the scoring preserved in these experiments.','Later coverage-gated scoring revisions do not replace the frozen evaluation reward used here.')
        if line.strip():parts.append(inline(line))
        i+=1
    return '\n'.join(parts)

PREAMBLE=r'''% Self-contained review manuscript adapted from marl_research_paper_midpoint.pdf.
% Compile twice with pdflatex. No external bibliography, images, or Markdown inputs required.
% Formatting follows MARL_Midpoint_Paper.tex: IEEEtran conference class.
\documentclass[conference]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb,booktabs,graphicx,array}
\usepackage{hyperref}
\usepackage{url}
\title{Adaptive Scheduling for Multi-Agent Reinforcement Learning Under Increasing Team Size and Communication Loss}
\author{\IEEEauthorblockN{Kaitlyn Lee}\IEEEauthorblockA{Robotics and Autonomous Systems\\Johns Hopkins University\\San Francisco, US\\klee308@jh.edu}}
\date{}
\begin{document}
\maketitle
\begin{abstract}
Communication scheduling must balance navigation quality, bandwidth demand, and dependence on information exchange. We evaluate recurrent multi-agent proximal policy optimization in cooperative SimpleSpread navigation using 15 training seeds, independently trained fixed-schedule baselines, a warm-started adaptive transmit gate, a frozen-policy communication ablation, and a matched-budget warm-start no-communication control. Three-agent evaluations use 500 held-out scenarios per seed with 0.4-unit minimum agent-start and landmark spacing. Adaptive scheduling achieves 90.69\% final-coverage success with 0.2099 attempted directed packets per episode, compared with 600 for full communication and 120 for a five-step schedule. However, 14 of 15 adaptive policies are silent throughout this cohort; forcing all transmit gates off reduces success by only 0.093 percentage points. Matched-budget no-communication training reaches 89.20\% success, substantially narrowing the gap to the original no-communication baseline. Additional 200-scenario evaluations show stable adaptive success under 10--50\% packet loss but severe degradation in complete coverage when frozen three-agent actors transfer to larger teams. These findings establish effective low-traffic navigation in the tested three-agent setting while limiting causal claims about communication benefits and exposing unresolved scalability and collision-avoidance challenges.
\end{abstract}
\begin{IEEEkeywords}Multi-agent reinforcement learning, communication scheduling, MAPPO, cooperative navigation, packet loss.\end{IEEEkeywords}

\section{Introduction and Research Objectives}
Cooperative multi-robot navigation requires agents to distribute themselves across goals using partial observations while managing interactions with teammates. Communication can supply otherwise unavailable state information, but continuous all-to-all exchange incurs a directed-link cost that grows quadratically with team size. Packet loss further complicates the relationship between transmission effort and useful information. A learned scheduler should therefore be evaluated jointly for navigation performance, attempted traffic, and actual dependence on delivered messages.

This study extends the midpoint investigation from preliminary single-seed baselines to a 15-seed experimental program. The primary operational target is final-step full-coverage success strictly above 90\% with fewer than 20\% of full-communication packet attempts. For three agents over 100 steps, the latter criterion is strictly fewer than 120 attempted directed packets per episode. Task return, partial coverage, and collision behavior are complementary outcomes: successful coverage does not imply collision-free navigation.

We address three questions. First, can a learned transmit gate attain the navigation and traffic targets under matched environmental conditions? Second, does its performance depend on online communication, or can initialization and additional optimization explain much of the improvement over an independently trained no-communication policy? Third, how do selected policies respond to packet loss and transfer to larger, denser teams? Independently trained baselines, a transmit-off intervention, a matched-budget warm-start control, and frozen-policy robustness and transfer tests address these questions.

Unlike the midpoint proposal, completed channel experiments do not compare policies explicitly conditioned on known versus unknown reliability. Loss rates are configured in the evaluator but absent from actor inputs. These are robustness tests of existing zero-loss-trained policies. Larger-team experiments likewise assess frozen three-agent actors rather than policies trained for each team size. These distinctions constrain interpretation of favorable point estimates.

\section{Related Work}
\subsection{Learned Communication and Scheduling}
Foerster et al.~\cite{foerster} studied learning communication protocols jointly with cooperative behavior. SchedNet~\cite{kim} makes scheduling part of multi-agent learning under communication constraints, while IC3Net~\cite{singh} learns controlled communication in cooperative and competitive tasks. These studies motivate making transmission a policy action. Here, fixed position/velocity payloads permit a focus on transmission timing, packet accounting, and controlled tests of whether messages explain observed performance.

\subsection{Cooperative Policy Optimization and Evaluation}
MAPPO demonstrates the utility of PPO-based training for cooperative multi-agent tasks~\cite{mappo}. PettingZoo supplies a common multi-agent environment interface supporting reproducible implementation~\cite{pettingzoo}. Our contribution is an empirical evaluation of recurrent navigation and scheduler training within a PettingZoo-compatible MPE2 adapter. We distinguish training-seed variability from episode variability, preserve held-out scenario pairing, and separate evaluation rewards from shaping objectives. Communication ablation and matched-budget no-communication training qualify comparisons that otherwise conflate communication with initialization and optimization work.

\section{Methods and Experimental Protocols}
'''
END=r'''
\section{Conclusion}
Across 15 training seeds, a warm-started adaptive scheduler satisfies the aggregate point-estimate target of greater than 90\% final-coverage success with fewer than 20\% of full-communication packet attempts. Traffic is approximately 0.21 packets per episode. This demonstrates a low-traffic operating point in the evaluated three-agent environment, but the success interval extends below 90\% and does not establish a confidence-qualified guarantee.

The controls substantially qualify the role of communication. Most adaptive policies are silent, disabling transmission has only a small aggregate effect, and matched-budget no-communication training improves markedly over the original baseline. Packet-loss stability is consistent with limited communication dependence rather than demonstrated loss-aware adaptation. Frozen-policy transfer preserves relative advantages but does not maintain high complete-coverage success or low collision rates at larger team sizes.

Future work should distinguish the benefits of initialization, training objectives, and action representation; evaluate communication-dependent scenarios and independent channel realizations; and investigate larger-team training and representations with sufficient local information capacity. Explicit loss-rate conditioning remains a separate experiment. The evidence supports efficient low-traffic navigation under the reported conditions, while leaving communication-specific coordination benefits and scalable safe performance unresolved.

\section*{Acknowledgments}
The author acknowledges Noah Adhikari for access to computing tools. OpenAI Codex assisted with repository implementation and manuscript preparation. Experimental records and source materials are available in the project repository~\cite{code}.

\begin{thebibliography}{9}
\bibitem{foerster} J.~N. Foerster, Y.~M. Assael, N. de Freitas, and S. Whiteson, ``Learning to communicate with deep multi-agent reinforcement learning,'' in \emph{Advances in Neural Information Processing Systems}, 2016. \url{https://arxiv.org/abs/1605.06676}.
\bibitem{kim} D. Kim, S. Moon, D. Hostallero, W.~J. Kang, T. Lee, K. Son, and Y. Yi, ``Learning to schedule communication in multi-agent reinforcement learning,'' in \emph{International Conference on Learning Representations}, 2019. \url{https://arxiv.org/abs/1902.01554}.
\bibitem{singh} A. Singh, T. Jain, and S. Sukhbaatar, ``Learning when to communicate at scale in multiagent cooperative and competitive tasks,'' in \emph{International Conference on Learning Representations}, 2019. \url{https://arxiv.org/abs/1812.09755}.
\bibitem{mappo} C. Yu, A. Velu, E. Vinitsky, J. Gao, Y. Wang, A. Bayen, and Y. Wu, ``The surprising effectiveness of PPO in cooperative multi-agent games,'' in \emph{Advances in Neural Information Processing Systems}, 2022. \url{https://arxiv.org/abs/2103.01955}.
\bibitem{pettingzoo} J.~K. Terry et al., ``PettingZoo: Gym for multi-agent reinforcement learning,'' in \emph{Advances in Neural Information Processing Systems}, 2021. \url{https://arxiv.org/abs/2009.14471}.
\bibitem{code} K. Lee and N. Adhikari, ``MARL-with-CommLoss-at-Scale,'' project repository, 2026. \url{https://github.com/kaitlynlee11/MARL-with-CommLoss-at-Scale}.
\end{thebibliography}
\end{document}
'''

def main():
    global table_count,equation_count
    table_count=equation_count=0
    sources=[DOCS/'navigation-communication-methods-protocols.md',DOCS/'navigation-communication-results-discussion.md']
    methods=convert(sources[0].read_text(encoding='utf-8'))
    results=convert(sources[1].read_text(encoding='utf-8'))
    assert table_count==6 and equation_count==4
    provenance='\n'.join('% Source: '+p.name+'; SHA256 '+hashlib.sha256(p.read_bytes()).hexdigest() for p in sources)
    tex=provenance+'\n'+PREAMBLE+methods+'\n\\section{Results and Discussion}\n'+results+END
    tex=re.sub(r'\b([A-Za-z])\\\(_([a-z0-9])\\\)',lambda m:r'\('+m[1]+'_'+m[2]+r'\)',tex)
    assert all(ord(c)<128 for c in tex),[ascii(c) for c in set(tex) if ord(c)>=128]
    OUT.write_text(tex,encoding='utf-8')
    print('Assembled self-contained manuscript:',OUT)

if __name__=='__main__':main()
