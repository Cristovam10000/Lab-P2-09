"""
Corpus simulado de fragmentos de manuais medicos em portugues.

Texto ficticio escrito em estilo de manual tecnico, com densidade alta
de jargao medico (cefaleia pulsatil, fotofobia, dispneia, poliuria, etc.)
para evidenciar o gap semantico em relacao a queries coloquiais do paciente.

Autorizado pelo enunciado do laboratorio:
"Crie um conjunto de dados simulado... voce pode gerar isso com IA,
focando em jargoes de TI, Direito ou Saude."
"""

MANUAIS: list[str] = [
    # 0 - Migranea / cefaleia primaria
    "Cefaleia primaria do tipo migranea caracteriza-se por episodios recorrentes "
    "de cefaleia pulsatil unilateral de intensidade moderada a forte, "
    "frequentemente acompanhada de nauseas, fotofobia e fonofobia. A duracao "
    "tipica varia entre 4 e 72 horas. Fatores desencadeantes comuns incluem "
    "estresse, privacao de sono, jejum prolongado e estimulos luminosos intensos.",

    # 1 - Hipertensao arterial sistemica
    "Hipertensao arterial sistemica e definida por niveis pressoricos "
    "persistentemente elevados, com pressao arterial sistolica maior ou igual "
    "a 140 mmHg e/ou diastolica maior ou igual a 90 mmHg em consultorio. "
    "Frequentemente assintomatica, pode manifestar-se com cefaleia occipital "
    "matinal, epistaxe e tontura. Constitui fator de risco maior para eventos "
    "cardiovasculares e renais.",

    # 2 - Diabetes mellitus tipo 2
    "Diabetes mellitus tipo 2 e uma doenca metabolica cronica caracterizada "
    "por hiperglicemia secundaria a resistencia periferica a insulina associada "
    "a disfuncao progressiva das celulas beta pancreaticas. Apresentacao "
    "classica inclui poliuria, polidipsia, polifagia e perda ponderal "
    "inexplicada. O diagnostico exige glicemia de jejum maior ou igual a "
    "126 mg/dL ou HbA1c maior ou igual a 6,5%.",

    # 3 - Asma bronquica
    "Asma bronquica e uma doenca inflamatoria cronica das vias aereas "
    "associada a hiper-responsividade bronquica e obstrucao reversivel ao "
    "fluxo aereo. O quadro clinico classico inclui dispneia paroxistica, "
    "sibilancia expiratoria, tosse seca e sensacao de aperto toracico, "
    "tipicamente piores durante a noite e madrugada. A confirmacao se da "
    "por espirometria com prova broncodilatadora positiva.",

    # 4 - Gastrite cronica
    "Gastrite cronica refere-se a inflamacao persistente da mucosa gastrica, "
    "comumente associada a infeccao por Helicobacter pylori ou uso prolongado "
    "de anti-inflamatorios nao esteroidais. Pacientes apresentam dispepsia "
    "epigastrica, plenitude pos-prandial, nauseas e, ocasionalmente, "
    "hematemese em casos com erosao mucosa. O diagnostico definitivo "
    "depende de endoscopia digestiva alta com biopsia.",

    # 5 - Infeccao do trato urinario
    "Infeccao do trato urinario baixa, ou cistite aguda nao complicada, "
    "manifesta-se classicamente com disuria, polaciuria, urgencia miccional "
    "e dor suprapubica. Pode haver hematuria macroscopica em uma minoria de "
    "casos. Escherichia coli e o agente etiologico mais frequente. O "
    "diagnostico clinico pode ser confirmado por urocultura quantitativa "
    "com mais de 100.000 UFC/mL.",

    # 6 - Dermatite atopica
    "Dermatite atopica e uma dermatose inflamatoria cronica e recidivante "
    "associada a disfuncao da barreira cutanea e desregulacao imunologica. "
    "Caracteriza-se por placas eritemato-descamativas pruriginosas com "
    "predilecao por areas flexurais como fossas antecubitais e poplíteas. "
    "O prurido intenso costuma comprometer significativamente o sono e "
    "a qualidade de vida.",

    # 7 - Otite media aguda
    "Otite media aguda corresponde a inflamacao infecciosa da orelha media "
    "com efusao timpanica, mais frequente na faixa etaria pediatrica. "
    "Apresenta otalgia intensa, otorreia em casos de perfuracao timpanica, "
    "hipoacusia condutiva e febre. A otoscopia revela membrana timpanica "
    "hiperemiada, opacificada e abaulada, com perda dos reflexos luminosos.",

    # 8 - Conjuntivite viral
    "Conjuntivite viral aguda, comumente causada por adenovirus, manifesta-se "
    "com hiperemia conjuntival, lacrimejamento abundante, secrecao serosa, "
    "sensacao de corpo estranho e fotofobia leve. Frequentemente acompanha "
    "linfadenopatia pre-auricular ipsilateral. E altamente contagiosa por "
    "contato direto e fomites, com periodo de transmissibilidade de "
    "aproximadamente 14 dias.",

    # 9 - Lombalgia mecanica
    "Lombalgia mecanica inespecifica e a forma mais prevalente de dor lombar, "
    "tipicamente desencadeada por esforco fisico, postura inadequada ou "
    "permanencia prolongada na posicao sentada. Caracteriza-se por dor de "
    "padrao mecanico, que piora com movimento e melhora com repouso, sem "
    "sinais de alerta neurologico como deficit motor, anestesia em sela "
    "ou perda esfincteriana.",

    # 10 - Transtorno de ansiedade generalizada
    "Transtorno de ansiedade generalizada caracteriza-se por preocupacao "
    "excessiva e persistente, dificil de controlar, presente na maioria dos "
    "dias por pelo menos seis meses. Sintomas somaticos associados incluem "
    "inquietacao, fadiga facil, dificuldade de concentracao, tensao muscular, "
    "irritabilidade e disturbios do sono. O quadro causa prejuizo funcional "
    "significativo em areas social e ocupacional.",

    # 11 - Anemia ferropriva
    "Anemia por deficiencia de ferro e a causa mais frequente de anemia em "
    "adultos e criancas, decorrente de balanco negativo entre absorcao e "
    "perda do mineral. Manifesta-se com astenia, palidez cutaneo-mucosa, "
    "dispneia aos esforcos, cefaleia e taquicardia. Os parametros laboratoriais "
    "incluem hemoglobina reduzida, microcitose, hipocromia e ferritina serica "
    "diminuida.",

    # 12 - Hipotireoidismo primario
    "Hipotireoidismo primario resulta de producao insuficiente de hormonios "
    "tireoidianos pela glandula tireoide, com elevacao compensatoria do TSH. "
    "Manifestacoes clinicas incluem fadiga, intolerancia ao frio, ganho ponderal, "
    "constipacao intestinal, pele seca, bradicardia, queda de cabelo e "
    "lentificacao do raciocinio. A tireoidite de Hashimoto e a etiologia "
    "mais comum em regioes com suficiencia iodica.",

    # 13 - Doenca do refluxo gastroesofagico
    "Doenca do refluxo gastroesofagico decorre do retorno anormal do conteudo "
    "gastrico ao esofago, geralmente associado a incompetencia do esfincter "
    "esofagico inferior. Os sintomas tipicos sao pirose retroesternal e "
    "regurgitacao acida, frequentemente piorados pelo decubito dorsal e "
    "pela ingesta de refeicoes volumosas ou gordurosas. Manifestacoes atipicas "
    "incluem tosse cronica, rouquidao matinal e laringite posterior.",

    # 14 - Rinossinusite aguda
    "Rinossinusite bacteriana aguda caracteriza-se por inflamacao da mucosa "
    "nasossinusal com duracao superior a dez dias ou piora apos melhora "
    "inicial. O quadro classico inclui obstrucao nasal, rinorreia purulenta "
    "anterior ou posterior, dor ou pressao facial sobre os seios paranasais "
    "comprometidos, hiposmia e febre. A complicacao orbitaria e neurologica, "
    "embora rara, exige reconhecimento imediato.",

    # 15 - Pneumonia adquirida na comunidade
    "Pneumonia adquirida na comunidade e uma infeccao aguda do parenquima "
    "pulmonar em pacientes sem exposicao hospitalar recente. Manifesta-se "
    "com febre, tosse produtiva com expectoracao purulenta, dispneia, dor "
    "toracica pleuritica e, em casos graves, taquipneia e hipoxemia. Streptococcus "
    "pneumoniae permanece como o agente etiologico mais identificado em "
    "adultos imunocompetentes.",

    # 16 - Sindrome do intestino irritavel
    "Sindrome do intestino irritavel e um transtorno funcional gastrointestinal "
    "cronico caracterizado por dor abdominal recorrente associada a alteracoes "
    "no habito intestinal, sem substrato organico identificavel. A dor "
    "tipicamente apresenta alivio apos a evacuacao. Subtipos clinicos incluem "
    "predominio de diarreia, predominio de constipacao e padrao misto, conforme "
    "criterios de Roma IV.",

    # 17 - Insonia cronica
    "Insonia cronica e definida por dificuldade persistente em iniciar ou "
    "manter o sono, despertar precoce ou sono nao reparador, ocorrendo ao "
    "menos tres noites por semana por mais de tres meses, com prejuizo "
    "diurno associado. Manifestacoes diurnas incluem fadiga, deficit "
    "atencional, irritabilidade, alteracao do humor e queda do desempenho "
    "cognitivo e laboral.",

    # 18 - Acidente vascular cerebral isquemico
    "Acidente vascular cerebral isquemico decorre de oclusao arterial com "
    "interrupcao do fluxo sanguineo a area encefalica, resultando em deficit "
    "neurologico focal de instalacao subita. Sinais sugestivos incluem "
    "hemiparesia, hemi-hipoestesia, afasia, disartria, desvio de rima labial "
    "e amaurose monocular transitoria. A janela terapeutica para tromboliticos "
    "endovenosos e estreita, exigindo identificacao e atendimento imediatos.",

    # 19 - Dengue classica
    "Dengue classica e uma arbovirose aguda de etiologia viral transmitida "
    "pela picada da femea infectada do Aedes aegypti. Apresenta inicio abrupto "
    "com febre alta, cefaleia retro-orbitaria, mialgia intensa, artralgia, "
    "exantema maculopapular e prostracao. Sinais de alarme como dor abdominal "
    "intensa, vomitos persistentes, hipotensao postural e sangramento mucoso "
    "indicam risco de evolucao para forma grave.",
]


assert len(MANUAIS) >= 20, "O corpus deve conter ao menos 20 fragmentos."
