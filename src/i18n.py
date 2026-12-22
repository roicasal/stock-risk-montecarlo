"""User-facing texts in English, Galician and Spanish.

The engine emits ``Notice`` objects: plain English strings that remember their key and
parameters, so that the interface can show them in another language.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.formatting import money, num, pct

LANGUAGES = ("en", "gl", "es")

# key: (English, Galician, Spanish)
TEXTS: dict[str, tuple[str, str, str]] = {
    # --- engine notices ---
    "no_sales": (
        "No sales in the history: risk cannot be estimated",
        "Sen vendas no histórico: non se pode estimar o risco",
        "Sin ventas en el histórico: no se puede estimar el riesgo",
    ),
    "poor_fit": (
        "Poor parametric fit, but too few sales to resample",
        "Axuste paramétrico pobre, pero hai poucas vendas para remostrar",
        "Ajuste paramétrico pobre, pero hay pocas ventas para remuestrear",
    ),
    "few_sale_days": (
        "Only {n} days with sales: estimates are very uncertain",
        "Só {n} días con vendas: estimacións moi incertas",
        "Solo {n} días con ventas: estimaciones muy inciertas",
    ),
    "autocorrelation": (
        "Demand is autocorrelated ({lag}): risk may be underestimated",
        "A demanda está autocorrelacionada ({lag}): o risco pode estar subestimado",
        "La demanda está autocorrelacionada ({lag}): el riesgo puede estar subestimado",
    ),
    "censored_days": (
        "Demand was hidden by stockouts on {n} days ({share}% of the history)",
        "A demanda quedou oculta por roturas de stock {n} días (o {share} % do histórico)",
        "La demanda quedó oculta por roturas de stock {n} días (el {share} % del histórico)",
    ),
    "all_censored": (
        "Every day with stock ended in a stockout: real demand is higher, by an unknown amount",
        "Todos os días con stock remataron en rotura: a demanda real é maior, sen saber canto",
        "Todos los días con stock acabaron en rotura: la demanda real es mayor, sin saber cuánto",
    ),
    "few_lead_times": (
        "Only {n} observed lead times: extreme delays are underrepresented",
        "Só {n} prazos observados: atrasos extremos infrarrepresentados",
        "Solo {n} plazos observados: retrasos extremos infrarrepresentados",
    ),
    "few_cycles": (
        "Few simulated cycles: increase horizon or n_paths",
        "Poucos ciclos simulados: aumenta horizon ou n_paths",
        "Pocos ciclos simulados: aumenta horizon o n_paths",
    ),
    "cover_exceeded": (
        "After a receipt there will be about {cover} days of stock, more than the {limit} you set: "
        "the limit applies to the lot, not to safety stock. If the product expires, lower the "
        "limit or the service level",
        "Ao recibir un pedido haberá stock para uns {cover} días, máis dos {limit} fixados: o "
        "límite aplícase ao lote, non ao stock de seguridade. Se o produto caduca, baixa o límite "
        "ou o nivel de servizo",
        "Al recibir un pedido habrá stock para unos {cover} días, más de los {limit} fijados: el "
        "límite se aplica al lote, no al stock de seguridad. Si el producto caduca, baja el "
        "límite o el nivel de servicio",
    ),
    "plan.overfull": (
        "The warehouse is already over its limit: {used} m³ in stock and in transit, against "
        "{limit} m³",
        "O almacén xa supera o límite: {used} m³ en stock e en camiño, fronte a {limit} m³",
        "El almacén ya supera el límite: {used} m³ en stock y en camino, frente a {limit} m³",
    ),
    "plan.no_volume": (
        "Products without a volume, not counted in the space used: {n}",
        "Produtos sen volume, que non contan no espazo ocupado: {n}",
        "Productos sin volumen, que no cuentan en el espacio ocupado: {n}",
    ),
    # --- CSV upload errors ---
    "csv.empty": ("The file is empty.", "O ficheiro está baleiro.", "El archivo está vacío."),
    "csv.unreadable": (
        "The CSV could not be read: check the separator and the quotes.",
        "Non se puido ler o CSV: revisa o separador e as comiñas.",
        "No se pudo leer el CSV: revisa el separador y las comillas.",
    ),
    "csv.columns": (
        "Missing columns: {columns}.", "Faltan columnas: {columns}.", "Faltan columnas: {columns}.",
    ),
    "csv.no_rows": (
        "The file has no data rows.", "O ficheiro non ten filas de datos.",
        "El archivo no tiene filas de datos.",
    ),
    "csv.blank": (
        "Row {row}: there are empty cells.", "Fila {row}: hai celas baleiras.",
        "Fila {row}: hay celdas vacías.",
    ),
    "csv.date": (
        "Row {row}: invalid date. Use YYYY-MM-DD or DD/MM/YYYY.",
        "Fila {row}: data non válida. Usa AAAA-MM-DD ou DD/MM/AAAA.",
        "Fila {row}: fecha no válida. Usa AAAA-MM-DD o DD/MM/AAAA.",
    ),
    "csv.thousands": (
        "Row {row}: sales use a thousands separator. Write 1000 without separators.",
        "Fila {row}: vendas con separador de millares. Escribe 1000 sen separadores.",
        "Fila {row}: ventas con separador de millares. Escribe 1000 sin separadores.",
    ),
    "csv.number": (
        "Row {row}: sales is not a number.", "Fila {row}: vendas non é un número.",
        "Fila {row}: ventas no es un número.",
    ),
    "csv.negative": (
        "Row {row}: negative sales. Remove the returns.",
        "Fila {row}: vendas negativas. Retira as devolucións.",
        "Fila {row}: ventas negativas. Quita las devoluciones.",
    ),
    "csv.integer": (
        "Row {row}: sales must be a whole number of units.",
        "Fila {row}: vendas debe ser un número enteiro de unidades.",
        "Fila {row}: ventas debe ser un número entero de unidades.",
    ),
    "csv.span": (
        "The dates span more than {years} years: check for a wrong one.",
        "As datas abarcan máis de {years} anos: revisa se hai algunha errada.",
        "Las fechas abarcan más de {years} años: revisa si hay alguna errónea.",
    ),
    "csv.short": (
        "At least {days} days of history are needed.",
        "Precísanse polo menos {days} días de histórico.",
        "Se necesitan al menos {days} días de histórico.",
    ),
    "csv.unusable": (
        "The files could not be used: {detail}.",
        "Non se puideron usar os ficheiros: {detail}.",
        "No se pudieron usar los archivos: {detail}.",
    ),
    "column.date": ("date", "data", "fecha"),
    "column.product_id": ("product", "produto", "producto"),
    "column.units_sold": ("sales", "vendas", "ventas"),
    # --- recommendation and exports ---
    "model.poisson": ("Poisson", "Poisson", "Poisson"),
    "model.negbin": ("Negative Binomial", "Binomial Negativa", "Binomial Negativa"),
    "model.empirical": ("Empirical bootstrap", "Bootstrap empírico", "Bootstrap empírico"),
    "headline.none": (
        "Do not order: there are no sales in the history",
        "Non pidas: non hai vendas no histórico", "No pidas: no hay ventas en el histórico",
    ),
    "headline.order": (
        "Order {n} units today", "Pide hoxe {n} unidades", "Pide hoy {n} unidades",
    ),
    "headline.wait_one": (
        "No need to order today. Expected in 1 day",
        "Hoxe non fai falta pedir. Prevese facelo en 1 día",
        "Hoy no hace falta pedir. Se prevé hacerlo en 1 día",
    ),
    "headline.wait": (
        "No need to order today. Expected in {n} days",
        "Hoxe non fai falta pedir. Prevese facelo en {n} días",
        "Hoy no hace falta pedir. Se prevé hacerlo en {n} días",
    ),
    "row.product": ("Product", "Produto", "Producto"),
    "row.data_until": ("Data until", "Datos ata", "Datos hasta"),
    "row.order_today": ("Quantity to order today", "Cantidade a pedir hoxe", "Cantidad a pedir hoy"),
    "row.reorder_point": ("Reorder point", "Punto de pedido", "Punto de pedido"),
    "row.safety_stock": ("Safety stock", "Stock de seguridade", "Stock de seguridad"),
    "row.capital": (
        "Mean capital tied up", "Capital inmobilizado medio", "Capital inmovilizado medio",
    ),
    "row.lot": ("Lot size", "Tamaño do lote", "Tamaño del lote"),
    "row.stock": ("Current stock", "Stock actual", "Stock actual"),
    "row.risk": (
        "Stockout risk before receiving an order placed today",
        "Risco de rotura antes de recibir un pedido feito hoxe",
        "Riesgo de rotura antes de recibir un pedido hecho hoy",
    ),
    "row.target": ("Target service level", "Nivel de servizo obxectivo", "Nivel de servicio objetivo"),
    "row.service": (
        "Simulated service level", "Nivel de servizo simulado", "Nivel de servicio simulado",
    ),
    "row.fill_rate": (
        "Units served over units demanded", "Unidades servidas sobre demandadas",
        "Unidades servidas sobre demandadas",
    ),
    "row.holding": (
        "Annual holding cost", "Custo anual de almacenamento", "Coste anual de almacenamiento",
    ),
    "row.lost_margin": (
        "Annual margin lost to stockouts", "Marxe anual perdida por roturas",
        "Margen anual perdido por roturas",
    ),
    "row.demand": ("Mean daily demand", "Demanda media diaria", "Demanda media diaria"),
    "row.lead_time": ("Mean lead time", "Prazo medio de entrega", "Plazo medio de entrega"),
    "row.model": ("Demand model", "Modelo de demanda", "Modelo de demanda"),
    "unit.units": ("units", "unidades", "unidades"),
    "unit.eur": ("€", "€", "€"),
    "unit.eur_year": ("€/year", "€/ano", "€/año"),
    "unit.pct": ("%", "%", "%"),
    "unit.units_day": ("units/day", "unidades/día", "unidades/día"),
    "unit.days": ("days", "días", "días"),
    "unit.none": ("", "", ""),
    "csv_export.item": ("item", "concepto", "concepto"),
    "csv_export.value": ("value", "valor", "valor"),
    "csv_export.unit": ("unit", "unidade", "unidad"),
    "file.recommendation": ("recommendation", "recomendacion", "recomendacion"),
    "file.template": ("sales-template", "modelo-vendas", "plantilla-ventas"),
    "html.title": (
        "Replenishment recommendation", "Recomendación de reposición",
        "Recomendación de reposición",
    ),
    "html.subtitle": (
        "Replenishment recommendation with data until {date}",
        "Recomendación de reposición con datos ata o {date}",
        "Recomendación de reposición con datos hasta el {date}",
    ),
    "html.details": ("Details", "Detalle", "Detalle"),
    "html.warnings": ("Warnings", "Avisos", "Avisos"),
    "html.footer": (
        "Monte Carlo estimate ({n} paths), assuming no other orders are in transit.",
        "Estimación por simulación de Monte Carlo ({n} traxectorias), supoñendo que non hai outros "
        "pedidos en camiño.",
        "Estimación por simulación de Monte Carlo ({n} trayectorias), suponiendo que no hay otros "
        "pedidos en camino.",
    ),
    # --- charts ---
    "chart.band": ("P10 to P90", "P10 a P90", "P10 a P90"),
    "chart.examples": ("Sample paths", "Traxectorias de exemplo", "Trayectorias de ejemplo"),
    "chart.median": ("P50 (median)", "P50 (mediana)", "P50 (mediana)"),
    "chart.prob_empty": (
        "Prob. of running out", "Prob. de quedar a cero", "Prob. de quedarse a cero",
    ),
    "chart.stock_axis": (
        "Closing stock (units)", "Stock ao peche (unidades)", "Stock al cierre (unidades)",
    ),
    "chart.covered": ("Demand covered", "Demanda cuberta", "Demanda cubierta"),
    "chart.risk": ("Stockout risk", "Risco de rotura", "Riesgo de rotura"),
    "chart.range": ("{a} to {b}", "{a} a {b}", "{a} a {b}"),
    "chart.demand_axis": (
        "Units demanded until the order arrives (model: {model})",
        "Unidades demandadas ata recibir o pedido (modelo: {model})",
        "Unidades demandadas hasta recibir el pedido (modelo: {model})",
    ),
    "chart.share_axis": ("% of simulations", "% das simulacións", "% de las simulaciones"),
    # --- app: data input ---
    "app.title": (
        "Stock risk simulator", "Simulador de risco de stock", "Simulador de riesgo de stock",
    ),
    "app.tagline": (
        "How much and when to reorder, from 10,000 simulations of uncertain demand and lead time.",
        "Canto e cando repoñer, con 10.000 simulacións de demanda e prazo de entrega incertos.",
        "Cuánto y cuándo reponer, con 10.000 simulaciones de demanda y plazo de entrega inciertos.",
    ),
    "app.source": ("Input data", "Datos de entrada", "Datos de entrada"),
    "app.source.example": ("Sample products", "Produtos de exemplo", "Productos de ejemplo"),
    "app.source.upload": ("My CSV", "O meu CSV", "Mi CSV"),
    "app.product": ("Product", "Produto", "Producto"),
    "example.P001": ("Whole milk 1L", "Leite enteiro 1L", "Leche entera 1L"),
    "example.P002": ("Craft beer", "Cervexa artesá", "Cerveza artesana"),
    "example.P003": ("Printer toner", "Tóner de impresora", "Tóner de impresora"),
    "example.P004": ("Industrial filter", "Filtro industrial", "Filtro industrial"),
    "example.P005": ("Spare valve", "Válvula de recambio", "Válvula de recambio"),
    "app.upload": ("Sales history", "Histórico de vendas", "Histórico de ventas"),
    "app.upload.help": (
        "The file is only processed in this session; it is not stored.",
        "O ficheiro só se procesa nesta sesión; non se garda.",
        "El archivo solo se procesa en esta sesión; no se guarda.",
    ),
    "app.format": ("Expected format", "Formato esperado", "Formato esperado"),
    "app.format.alt": (
        "Example of the CSV format", "Exemplo do formato do CSV", "Ejemplo del formato del CSV",
    ),
    "app.format.help": (
        "One row per day and product, in whole units. Commas or semicolons both work, and dates "
        "can be 2025-03-01 or 01/03/2025. Days without a row count as 0 sales, unless the file "
        "writes zeros. Optional: a “stock” column with the units left at closing time, to "
        "correct for stockouts.",
        "Unha fila por día e produto, en unidades enteiras. Vale coma ou punto e coma, e datas "
        "2025-03-01 ou 01/03/2025. Os días sen fila cóntanse como 0 vendas, salvo que o ficheiro "
        "xa escriba ceros. Opcional: unha columna «stock» coas unidades que quedan ao pechar, "
        "para corrixir as roturas.",
        "Una fila por día y producto, en unidades enteras. Vale coma o punto y coma, y fechas "
        "2025-03-01 o 01/03/2025. Los días sin fila cuentan como 0 ventas, salvo que el archivo "
        "ya escriba ceros. Opcional: una columna «stock» con las unidades que quedan al cerrar, "
        "para corregir las roturas.",
    ),
    "app.guide.coffee": ("Coffee 250g", "Café 250g", "Café 250g"),
    "app.guide.tea": ("Green tea", "Té verde", "Té verde"),
    "app.template": ("Download template", "Descargar modelo", "Descargar plantilla"),
    "app.upload.prompt": (
        "Upload a CSV to see the recommendation.", "Sube un CSV para ver a recomendación.",
        "Sube un CSV para ver la recomendación.",
    ),
    # --- app: sidebar ---
    "app.parameters": ("Parameters", "Parámetros", "Parámetros"),
    "app.service.help": (
        "Share of replenishment cycles that should end without a stockout.",
        "Porcentaxe de ciclos de reposición que deben rematar sen rotura.",
        "Porcentaje de ciclos de reposición que deben terminar sin rotura.",
    ),
    "app.stock": ("Current stock (units)", "Stock actual (unidades)", "Stock actual (unidades)"),
    "app.stock.help": (
        "Assumes no other orders are in transit.",
        "Supoñemos que non hai outros pedidos en camiño.",
        "Suponemos que no hay otros pedidos en camino.",
    ),
    "app.lead": ("Supplier lead time", "Prazo do provedor", "Plazo del proveedor"),
    "app.lead.history": (
        "Use historical lead times", "Usar os prazos históricos", "Usar los plazos históricos",
    ),
    "app.lead.history.help": (
        "Turn off to set the mean and variability yourself.",
        "Desactívao para fixar ti a media e a variabilidade.",
        "Desactívalo para fijar tú la media y la variabilidad.",
    ),
    "app.lead.mean": ("Mean (days)", "Media (días)", "Media (días)"),
    "app.lead.std": ("Variability (± days)", "Variabilidade (± días)", "Variabilidad (± días)"),
    "app.lead.std.help": (
        "Standard deviation: how far it usually strays from the mean.",
        "Desviación típica: canto se afasta normalmente da media.",
        "Desviación típica: cuánto se aleja normalmente de la media.",
    ),
    "app.economics": ("Economics", "Economía", "Economía"),
    "app.cost": ("Unit cost (€)", "Custo unitario (€)", "Coste unitario (€)"),
    "app.markup": ("Markup over cost (%)", "Marxe sobre o custo (%)", "Margen sobre el coste (%)"),
    "app.markup.help": (
        "Values lost sales. It does not change the reorder point, which depends on the service "
        "level.",
        "Valora as vendas perdidas. Non cambia o punto de pedido, que depende do nivel de servizo.",
        "Valora las ventas perdidas. No cambia el punto de pedido, que depende del nivel de "
        "servicio.",
    ),
    "app.cover": (
        "Maximum cover or shelf life (days)", "Cobertura máxima ou caducidade (días)",
        "Cobertura máxima o caducidad (días)",
    ),
    "app.cover.help": (
        "Optional. Each lot will not exceed mean sales over those days.",
        "Opcional. Cada lote non superará a venda media deses días.",
        "Opcional. Cada lote no superará la venta media de esos días.",
    ),
    "app.cover.none": ("No limit", "Sen límite", "Sin límite"),
    "app.costs": (
        "Ordering and holding costs", "Custos de pedido e almacén", "Costes de pedido y almacén",
    ),
    "app.order_cost": (
        "Fixed cost per order (€)", "Custo fixo por pedido (€)", "Coste fijo por pedido (€)",
    ),
    "app.holding": (
        "Annual holding cost (% of cost)", "Custo anual de almacenamento (% do custo)",
        "Coste anual de almacenamiento (% del coste)",
    ),
    # --- app: results ---
    "app.spinner": (
        "Simulating 10,000 paths…", "Simulando 10.000 traxectorias…",
        "Simulando 10.000 trayectorias…",
    ),
    "app.summary": (
        "**{name}** · If you order today, the probability of running out before the order arrives "
        "is **{risk}**. “Today” is the last day with data: {date}.",
        "**{name}** · Se pides hoxe, a probabilidade de quedar sen stock antes de recibir o pedido "
        "é do **{risk}**. «Hoxe» é o último día con datos: {date}.",
        "**{name}** · Si pides hoy, la probabilidad de quedarte sin stock antes de recibir el "
        "pedido es del **{risk}**. «Hoy» es el último día con datos: {date}.",
    ),
    "app.metric.order": ("Order today", "Pedir hoxe", "Pedir hoy"),
    "app.metric.units": ("{n} units", "{n} uds", "{n} uds"),
    "app.metric.capital": ("Capital tied up", "Capital inmobilizado", "Capital inmovilizado"),
    "app.metric.reorder.help": (
        "When stock falls to this level, it is time to order.",
        "Cando o stock baixe ata aquí, toca pedir.", "Cuando el stock baje hasta aquí, toca pedir.",
    ),
    "app.metric.safety.help": (
        "Buffer over mean demand during the lead time.",
        "Colchón sobre a demanda media durante o prazo de entrega.",
        "Colchón sobre la demanda media durante el plazo de entrega.",
    ),
    "app.metric.capital.help": (
        "Value of the mean stock under this policy.",
        "Valor do stock medio seguindo esta política.",
        "Valor del stock medio siguiendo esta política.",
    ),
    "app.capped": (
        "Lot limited by the maximum cover: {lot} units instead of the economic order quantity of "
        "{eoq}.",
        "Lote limitado pola cobertura máxima: {lot} unidades en vez das {eoq} do lote económico.",
        "Lote limitado por la cobertura máxima: {lot} unidades en vez de las {eoq} del lote "
        "económico.",
    ),
    "app.download.csv": ("Download CSV", "Descargar CSV", "Descargar CSV"),
    "app.download.html": (
        "Download printable report", "Descargar informe para imprimir",
        "Descargar informe para imprimir",
    ),
    "app.fan": ("Projected stock", "Evolución prevista do stock", "Evolución prevista del stock"),
    "app.fan.caption": (
        "Following the recommendation. Click “Sample paths” in the legend to see individual "
        "simulations.",
        "Seguindo a recomendación. Preme «Traxectorias de exemplo» na lenda para ver simulacións "
        "concretas.",
        "Siguiendo la recomendación. Pulsa «Trayectorias de ejemplo» en la leyenda para ver "
        "simulaciones concretas.",
    ),
    "app.fan.alt": (
        "Projected stock with 10th, 50th and 90th percentiles; reorder point at {n}",
        "Stock previsto con percentís 10, 50 e 90; punto de pedido en {n}",
        "Stock previsto con percentiles 10, 50 y 90; punto de pedido en {n}",
    ),
    "app.ltd": (
        "Demand during the lead time", "Demanda durante o prazo de entrega",
        "Demanda durante el plazo de entrega",
    ),
    "app.ltd.threshold": ("Risk zone starts at", "Zona de risco a partir de", "Zona de riesgo desde"),
    "app.ltd.alt": (
        "Distribution of lead time demand, {model} model",
        "Distribución da demanda no prazo de entrega, modelo {model}",
        "Distribución de la demanda en el plazo de entrega, modelo {model}",
    ),
    "app.ltd.caption": (
        "Risk per cycle under this policy: {risk}. It is usually larger than the red zone because "
        "stock tends to be already below the reorder point when the order is placed.",
        "Risco por ciclo ao seguir a política: {risk}. Adoita ser maior ca a zona vermella porque "
        "ao pedir o stock xa adoita estar por debaixo do punto de pedido.",
        "Riesgo por ciclo al seguir la política: {risk}. Suele ser mayor que la zona roja porque "
        "al pedir el stock ya suele estar por debajo del punto de pedido.",
    ),
    "app.details": (
        "Model and cost details", "Detalle do modelo e dos custos",
        "Detalle del modelo y de los costes",
    ),
    "app.metric.holding": (
        "Holding cost per year", "Almacenamento ao ano", "Almacenamiento al año",
    ),
    "app.metric.lost": ("Margin lost per year", "Marxe perdida ao ano", "Margen perdido al año"),
    "app.metric.lost.help": (
        "Sales that would be lost to stockouts under this policy.",
        "Vendas que se perderían por roturas, seguindo esta política.",
        "Ventas que se perderían por roturas, siguiendo esta política.",
    ),
    "app.history": (
        "History: {days} days, {share} without sales.", "Histórico: {days} días, {share} sen vendas.",
        "Histórico: {days} días, {share} sin ventas.",
    ),
    "app.weekly.yes": (
        "Weekly profile: yes, demand depends on the weekday.",
        "Perfil semanal: si, a demanda cambia segundo o día.",
        "Perfil semanal: sí, la demanda cambia según el día.",
    ),
    "app.weekly.no": (
        "Weekly profile: not detected.", "Perfil semanal: non detectado.",
        "Perfil semanal: no detectado.",
    ),
    "app.reason.poisson": (
        "Poisson describes the data well: the variance is close to the mean.",
        "Poisson describe ben os datos: a varianza é semellante á media.",
        "Poisson describe bien los datos: la varianza es similar a la media.",
    ),
    "app.reason.negbin": (
        "Demand varies more than Poisson allows, and the Negative Binomial fits well.",
        "A demanda varía máis do que admite Poisson, e a Binomial Negativa axústase ben.",
        "La demanda varía más de lo que admite Poisson, y la Binomial Negativa se ajusta bien.",
    ),
    "app.reason.empirical": (
        "Neither Poisson nor the Negative Binomial passes the fit test, so actual sales are "
        "resampled.",
        "Nin Poisson nin a Binomial Negativa superan o test de axuste, así que se remostran as "
        "vendas reais.",
        "Ni Poisson ni la Binomial Negativa superan el test de ajuste, así que se remuestrean las "
        "ventas reales.",
    ),
    "app.reason.poor": (
        "No model fits well and there are too few sales to resample: treat the result with caution.",
        "Ningún modelo se axusta ben e hai poucas vendas para remostrar: toma o resultado con "
        "cautela.",
        "Ningún modelo se ajusta bien y hay pocas ventas para remuestrear: toma el resultado con "
        "cautela.",
    ),
    # --- app: data quality and portfolio ---
    "app.source.stockouts": ("Store with stockouts", "Tenda con roturas", "Tienda con roturas"),
    "app.source.database": ("Store database", "Base de datos", "Base de datos"),
    "app.db.empty": (
        "The database has no sales yet. Load them with the API (POST /ingest).",
        "A base de datos aínda non ten vendas. Cárgaas coa API (POST /ingest).",
        "La base de datos aún no tiene ventas. Cárgalas con la API (POST /ingest).",
    ),
    "app.db.error": (
        "The database is not available. The other data sources still work.",
        "A base de datos non está dispoñible. As outras fontes de datos seguen funcionando.",
        "La base de datos no está disponible. Las otras fuentes de datos siguen funcionando.",
    ),
    "app.view": ("View", "Vista", "Vista"),
    "app.view.product": ("Single product", "Un produto", "Un producto"),
    "app.view.portfolio": ("Portfolio plan", "Plan de compras", "Plan de compras"),
    "app.reading": ("Checking the files…", "Revisando os ficheiros…", "Revisando los archivos…"),
    "app.upload.more": (
        "Costs, stock and orders (optional)",
        "Custos, stock e pedidos (opcional)",
        "Costes, stock y pedidos (opcional)",
    ),
    "app.upload.products": ("Products", "Produtos", "Productos"),
    "app.upload.products.help": (
        "Columns: product, cost and, if known, stock, price, volume (m³), moq and pack_size.",
        "Columnas: produto, custo e, se se coñecen, stock, prezo, volume (m³), pedido_minimo e "
        "unidades_caixa.",
        "Columnas: producto, coste y, si se conocen, stock, precio, volumen (m³), pedido_minimo "
        "y unidades_caja.",
    ),
    "app.upload.orders": ("Supplier orders", "Pedidos a provedores", "Pedidos a proveedores"),
    "app.upload.orders.help": (
        "Columns: product, order_date, receipt_date (empty if in transit) and quantity.",
        "Columnas: produto, data_pedido, data_entrega (baleira se está en camiño) e cantidade.",
        "Columnas: producto, fecha_pedido, fecha_entrega (vacía si está en camino) y cantidad.",
    ),
    "app.censored": (
        "Stockouts hid demand on {n} of {days} days. The store sold {observed} units a day; "
        "estimated demand is {corrected} ({change} more).",
        "As roturas ocultaron demanda en {n} de {days} días. A tenda vendeu {observed} unidades "
        "ao día; a demanda estimada é de {corrected} (un {change} máis).",
        "Las roturas ocultaron demanda en {n} de {days} días. La tienda vendió {observed} "
        "unidades al día; la demanda estimada es de {corrected} (un {change} más).",
    ),
    "app.transit": (
        "There are {n} units in transit that this view does not count. The portfolio plan does.",
        "Hai {n} unidades en camiño que esta vista non conta. O plan de compras si.",
        "Hay {n} unidades en camino que esta vista no cuenta. El plan de compras sí.",
    ),
    "quality.title": (
        "Data quality: {score} / 100 ({grade})",
        "Calidade dos datos: {score} / 100 ({grade})",
        "Calidad de los datos: {score} / 100 ({grade})",
    ),
    "quality.good": ("good", "boa", "buena"),
    "quality.usable": ("usable", "aceptable", "aceptable"),
    "quality.poor": ("poor", "mala", "mala"),
    "quality.rows_read": ("Rows read", "Filas lidas", "Filas leídas"),
    "quality.rows_discarded": ("Discarded", "Descartadas", "Descartadas"),
    "quality.duplicates_removed": (
        "Duplicates removed",
        "Duplicados eliminados",
        "Duplicados eliminados",
    ),
    "quality.outliers": ("Extreme sales", "Vendas extremas", "Ventas extremas"),
    "quality.missing_days_unknown": ("Unknown days", "Días descoñecidos", "Días desconocidos"),
    "quality.severity": ("Severity", "Gravidade", "Gravedad"),
    "quality.severity.error": ("Error", "Erro", "Error"),
    "quality.severity.warning": ("Warning", "Aviso", "Aviso"),
    "quality.severity.info": ("Note", "Nota", "Nota"),
    "quality.file": ("File", "Ficheiro", "Archivo"),
    "quality.sales": ("Sales", "Vendas", "Ventas"),
    "quality.products": ("Products", "Produtos", "Productos"),
    "quality.orders": ("Orders", "Pedidos", "Pedidos"),
    "quality.issues": ("Issue", "Incidencia", "Incidencia"),
    "quality.count": ("Count", "Cantidade", "Cantidad"),
    "quality.rows": ("First rows", "Primeiras filas", "Primeras filas"),
    "quality.none": (
        "No issues found.",
        "Non se atoparon incidencias.",
        "No se encontraron incidencias.",
    ),
    "quality.download": ("Download report", "Descargar informe", "Descargar informe"),
    "quality.download.rows": (
        "Download discarded rows",
        "Descargar filas descartadas",
        "Descargar filas descartadas",
    ),
    "quality.issue.unused_columns": ("Columns not used", "Columnas sen usar", "Columnas sin usar"),
    "quality.issue.month_first": (
        "Dates read as month/day/year",
        "Datas lidas como mes/día/ano",
        "Fechas leídas como mes/día/año",
    ),
    "quality.issue.missing_product": (
        "Rows without a product",
        "Filas sen produto",
        "Filas sin producto",
    ),
    "quality.issue.invalid_date": (
        "Missing or impossible dates",
        "Datas que faltan ou imposibles",
        "Fechas que faltan o imposibles",
    ),
    "quality.issue.date_out_of_range": (
        "Dates too old or in the future",
        "Datas demasiado antigas ou futuras",
        "Fechas demasiado antiguas o futuras",
    ),
    "quality.issue.invalid_quantity": (
        "Quantities that are missing, ambiguous or not whole",
        "Cantidades que faltan, ambiguas ou non enteiras",
        "Cantidades que faltan, ambiguas o no enteras",
    ),
    "quality.issue.invalid_closing_stock": (
        "Closing stock not valid, treated as unknown",
        "Stock ao peche non válido, tómase como descoñecido",
        "Stock al cierre no válido, se toma como desconocido",
    ),
    "quality.issue.invalid_available_stock": (
        "Available stock not valid, treated as unknown",
        "Stock dispoñible non válido, tómase como descoñecido",
        "Stock disponible no válido, se toma como desconocido",
    ),
    "quality.issue.impossible_return": (
        "Returns larger than recent sales: input errors",
        "Devolucións maiores ca as vendas recentes: erros",
        "Devoluciones mayores que las ventas recientes: errores",
    ),
    "quality.issue.returns": (
        "Returns, kept apart from sales",
        "Devolucións, separadas das vendas",
        "Devoluciones, separadas de las ventas",
    ),
    "quality.issue.exact_duplicates": (
        "Repeated rows, removed",
        "Filas repetidas, eliminadas",
        "Filas repetidas, eliminadas",
    ),
    "quality.issue.conflicting_duplicates": (
        "Different rows for the same day: the last one is kept",
        "Filas distintas para o mesmo día: queda a última",
        "Filas distintas para el mismo día: queda la última",
    ),
    "quality.issue.rows_added_up": (
        "Sales of the same day, added up",
        "Vendas do mesmo día, sumadas",
        "Ventas del mismo día, sumadas",
    ),
    "quality.issue.outliers": (
        "Extreme sales, discarded: the day is left as unknown",
        "Vendas extremas, descartadas: o día queda como descoñecido",
        "Ventas extremas, descartadas: el día queda como desconocido",
    ),
    "quality.issue.long_gaps": (
        "Days inside long gaps without any sale in the store",
        "Días en ocos longos sen ningunha venda na tenda",
        "Días en huecos largos sin ninguna venta en la tienda",
    ),
    "quality.issue.late_products": (
        "Products that start later than the file",
        "Produtos que empezan máis tarde ca o ficheiro",
        "Productos que empiezan más tarde que el archivo",
    ),
    "quality.issue.days_filled": (
        "Days without a row, filled with 0 sales",
        "Días sen fila, cubertos con 0 vendas",
        "Días sin fila, rellenados con 0 ventas",
    ),
    "quality.issue.days_unknown": (
        "Unknown days, left out instead of counted as 0",
        "Días descoñecidos, excluídos en vez de contar como 0",
        "Días desconocidos, excluidos en vez de contar como 0",
    ),
    "quality.issue.invalid_cost": (
        "Unit cost missing or not positive",
        "Custo unitario que falta ou non é positivo",
        "Coste unitario que falta o no es positivo",
    ),
    "quality.issue.default_order_cost": (
        "Order cost missing: default used",
        "Falta o custo de pedido: úsase o valor por defecto",
        "Falta el coste de pedido: se usa el valor por defecto",
    ),
    "quality.issue.default_holding_rate": (
        "Holding cost missing: default used",
        "Falta o custo de almacenamento: úsase o valor por defecto",
        "Falta el coste de almacenamiento: se usa el valor por defecto",
    ),
    "quality.issue.default_current_stock": (
        "Current stock missing: 0 used",
        "Falta o stock actual: úsase 0",
        "Falta el stock actual: se usa 0",
    ),
    "quality.issue.invalid_unit_price": (
        "Price not valid, ignored",
        "Prezo non válido, ignorado",
        "Precio no válido, ignorado",
    ),
    "quality.issue.invalid_unit_volume": (
        "Volume not valid, ignored",
        "Volume non válido, ignorado",
        "Volumen no válido, ignorado",
    ),
    "quality.issue.invalid_min_order_qty": (
        "Minimum order not valid, ignored",
        "Pedido mínimo non válido, ignorado",
        "Pedido mínimo no válido, ignorado",
    ),
    "quality.issue.invalid_order_multiple": (
        "Units per box not valid, ignored",
        "Unidades por caixa non válidas, ignoradas",
        "Unidades por caja no válidas, ignoradas",
    ),
    "quality.issue.repeated_products": (
        "Repeated products: the last row is kept",
        "Produtos repetidos: queda a última fila",
        "Productos repetidos: queda la última fila",
    ),
    "quality.issue.invalid_receipt": (
        "Receipt dates that cannot be read",
        "Datas de entrega ilexibles",
        "Fechas de entrega ilegibles",
    ),
    "quality.issue.received_before_ordered": (
        "Orders received before they were placed",
        "Pedidos recibidos antes de facerse",
        "Pedidos recibidos antes de hacerse",
    ),
    "quality.issue.inconsistent_lead_time": (
        "Lead time does not match the dates: the dates are used",
        "O prazo non cadra coas datas: úsanse as datas",
        "El plazo no cuadra con las fechas: se usan las fechas",
    ),
    "quality.issue.repeated_orders": (
        "Repeated orders: the last row is kept",
        "Pedidos repetidos: queda a última fila",
        "Pedidos repetidos: queda la última fila",
    ),
    "quality.issue.in_transit": ("Orders in transit", "Pedidos en camiño", "Pedidos en camino"),
    "quality.issue.in_transit_without_quantity": (
        "Orders in transit without a quantity: not counted",
        "Pedidos en camiño sen cantidade: non se contan",
        "Pedidos en camino sin cantidad: no se cuentan",
    ),
    "quality.issue.unknown_products": (
        "Products missing from the product file: left out",
        "Produtos que non están no ficheiro de produtos: excluídos",
        "Productos que no están en el archivo de productos: excluidos",
    ),
    "plan.intro": (
        "Decides what to order today for all products at once, within your budget and space.",
        "Decide que pedir hoxe de todos os produtos á vez, dentro do teu orzamento e espazo.",
        "Decide qué pedir hoy de todos los productos a la vez, dentro de tu presupuesto y "
        "espacio.",
    ),
    "plan.prompt": (
        "Set your limits and run the optimization to see the plan.",
        "Fixa os teus límites e executa a optimización para ver o plan.",
        "Fija tus límites y ejecuta la optimización para ver el plan.",
    ),
    "plan.run": (
        "Run batch optimization",
        "Executar optimización por lotes",
        "Ejecutar optimización por lotes",
    ),
    "plan.progress": (
        "Simulating products: {done} of {total}",
        "Simulando produtos: {done} de {total}",
        "Simulando productos: {done} de {total}",
    ),
    "plan.budget": ("Maximum budget (€)", "Orzamento máximo (€)", "Presupuesto máximo (€)"),
    "plan.budget.help": (
        "Purchase value of today’s orders. Fixed order costs are not included.",
        "Valor de compra dos pedidos de hoxe. Non inclúe os custos fixos por pedido.",
        "Valor de compra de los pedidos de hoy. No incluye los costes fijos por pedido.",
    ),
    "plan.space": ("Maximum space (m³)", "Espazo máximo (m³)", "Espacio máximo (m³)"),
    "plan.space.help": (
        "Warehouse capacity. Counts current stock, orders in transit and the new orders, as if "
        "nothing were sold before they arrive.",
        "Capacidade do almacén. Conta o stock actual, os pedidos en camiño e os novos, coma se "
        "non se vendese nada antes de recibilos.",
        "Capacidad del almacén. Cuenta el stock actual, los pedidos en camino y los nuevos, como "
        "si no se vendiera nada antes de recibirlos.",
    ),
    "plan.service": ("Service target (%)", "Obxectivo de servizo (%)", "Objetivo de servicio (%)"),
    "plan.service.help": (
        "Probability of not running out between the arrival of today’s order and the next one.",
        "Probabilidade de non quedar sen stock entre a chegada do pedido de hoxe e a do seguinte.",
        "Probabilidad de no quedarse sin stock entre la llegada del pedido de hoy y la del "
        "siguiente.",
    ),
    "plan.review": (
        "Days until the next order",
        "Días ata o seguinte pedido",
        "Días hasta el siguiente pedido",
    ),
    "plan.review.help": (
        "When you will be able to order again. Today’s order must last until that one arrives.",
        "Cando poderás volver pedir. O pedido de hoxe debe durar ata que chegue ese.",
        "Cuándo podrás volver a pedir. El pedido de hoy debe durar hasta que llegue ese.",
    ),
    "plan.catalog": (
        "Product data and other settings",
        "Datos dos produtos e outros axustes",
        "Datos de los productos y otros ajustes",
    ),
    "plan.catalog.help": (
        "Edit any value before running. Changes made in the single-product view do not apply "
        "here.",
        "Edita calquera valor antes de executar. Os cambios feitos na vista dun produto non se "
        "aplican aquí.",
        "Edita cualquier valor antes de ejecutar. Los cambios hechos en la vista de un producto "
        "no se aplican aquí.",
    ),
    "plan.price": ("Sale price (€)", "Prezo de venda (€)", "Precio de venta (€)"),
    "plan.volume": ("Volume (m³/unit)", "Volume (m³/unidade)", "Volumen (m³/unidad)"),
    "plan.moq": ("Minimum order", "Pedido mínimo", "Pedido mínimo"),
    "plan.multiple": ("Units per box", "Unidades por caixa", "Unidades por caja"),
    "plan.markup.help": (
        "Only for products without a sale price.",
        "Só para os produtos sen prezo de venda.",
        "Solo para los productos sin precio de venta.",
    ),
    "plan.lead.mean": ("Lead time: mean (days)", "Prazo: media (días)", "Plazo: media (días)"),
    "plan.lead.std": (
        "Lead time: variability (± days)",
        "Prazo: variabilidade (± días)",
        "Plazo: variabilidad (± días)",
    ),
    "plan.lead.help": (
        "Only for products without received orders.",
        "Só para os produtos sen pedidos recibidos.",
        "Solo para los productos sin pedidos recibidos.",
    ),
    "plan.cover": (
        "Excess stock above (days of demand)",
        "Exceso de stock a partir de (días de demanda)",
        "Exceso de stock a partir de (días de demanda)",
    ),
    "plan.cover.help": (
        "The reorder point is always kept, even if it covers more days.",
        "O punto de pedido consérvase sempre, aínda que cubra máis días.",
        "El punto de pedido se conserva siempre, aunque cubra más días.",
    ),
    "plan.orders": ("Recommended purchases", "Compras recomendadas", "Compras recomendadas"),
    "plan.met": (
        "Every product reaches the {target} target.",
        "Todos os produtos chegan ao obxectivo do {target}.",
        "Todos los productos llegan al objetivo del {target}.",
    ),
    "plan.unmet": (
        "The limits do not allow every product to reach {target}. Below the target: {cuts}. "
        "Missing for all of them: {missing}.",
        "Os límites non permiten que todos os produtos cheguen ao {target}. Por debaixo do "
        "obxectivo: {cuts}. Para cubrilos todos faltan: {missing}.",
        "Los límites no permiten que todos los productos lleguen al {target}. Por debajo del "
        "objetivo: {cuts}. Para cubrirlos todos faltan: {missing}.",
    ),
    "plan.cut.item": (
        "{name} ({given} of {wanted} units)",
        "{name} ({given} de {wanted} uds)",
        "{name} ({given} de {wanted} uds)",
    ),
    "plan.extra.budget": (
        "{amount} of budget",
        "{amount} de orzamento",
        "{amount} de presupuesto",
    ),
    "plan.extra.space": (
        "{amount} m³ of space",
        "{amount} m³ de espazo",
        "{amount} m³ de espacio",
    ),
    "plan.and": (" and ", " e ", " y "),
    "plan.not_optimal": (
        "The solver ran out of time: the plan respects the limits, but a better one may exist.",
        "O cálculo esgotou o tempo: o plan respecta os límites, pero podería haber un mellor.",
        "El cálculo agotó el tiempo: el plan respeta los límites, pero podría haber uno mejor.",
    ),
    "plan.status.full": ("Best lot", "Lote óptimo", "Lote óptimo"),
    "plan.status.smaller_lot": (
        "Smaller lot, target met",
        "Lote menor, cumpre o obxectivo",
        "Lote menor, cumple el objetivo",
    ),
    "plan.status.trimmed": (
        "Cut, below target",
        "Recortado, baixo o obxectivo",
        "Recortado, bajo el objetivo",
    ),
    "plan.status.postponed": (
        "Not ordered, below target",
        "Sen pedir, baixo o obxectivo",
        "Sin pedir, bajo el objetivo",
    ),
    "plan.status.not_needed": ("No order needed", "Non fai falta pedir", "No hace falta pedir"),
    "plan.col.target": (
        "Needed for the target",
        "Necesario para o obxectivo",
        "Necesario para el objetivo",
    ),
    "plan.col.target.help": (
        "Smallest order that reaches the service target.",
        "Pedido máis pequeno que chega ao obxectivo de servizo.",
        "Pedido más pequeño que llega al objetivo de servicio.",
    ),
    "plan.col.status": ("Status", "Estado", "Estado"),
    "plan.col.spend": ("Spend", "Gasto", "Gasto"),
    "plan.col.before": ("Risk without ordering", "Risco sen pedir", "Riesgo sin pedir"),
    "plan.col.after": ("Risk with the plan", "Risco co plan", "Riesgo con el plan"),
    "plan.col.risk.help": (
        "Probability of running out between the arrival of today’s order and the next one.",
        "Probabilidade de quedar sen stock entre a chegada do pedido de hoxe e a do seguinte.",
        "Probabilidad de quedarse sin stock entre la llegada del pedido de hoy y la del "
        "siguiente.",
    ),
    "plan.col.margin": ("Margin at risk", "Marxe en risco", "Margen en riesgo"),
    "plan.col.margin.help": (
        "Expected loss if nothing is ordered today.",
        "Perda esperada se hoxe non se pide nada.",
        "Pérdida esperada si hoy no se pide nada.",
    ),
    "plan.col.transit": ("In transit", "En camiño", "En camino"),
    "plan.metric.spend": ("Spend today", "Gasto de hoxe", "Gasto de hoy"),
    "plan.metric.saving": (
        "Less capital than ordering separately",
        "Menos capital ca pedindo por separado",
        "Menos capital que pidiendo por separado",
    ),
    "plan.metric.saving.help": (
        "Difference with using the reorder point and economic lot of each product, without "
        "limits.",
        "Diferenza fronte a usar o punto de pedido e o lote económico de cada produto, sen "
        "límites.",
        "Diferencia frente a usar el punto de pedido y el lote económico de cada producto, sin "
        "límites.",
    ),
    "plan.metric.saved.help": (
        "Expected margin that would be lost if nothing were ordered today.",
        "Marxe esperada que se perdería se hoxe non se pedise nada.",
        "Margen esperado que se perdería si hoy no se pidiera nada.",
    ),
    "plan.download": ("Download plan (CSV)", "Descargar plan (CSV)", "Descargar plan (CSV)"),
    "file.plan": ("purchase-plan", "plan-de-compras", "plan-de-compras"),
    "plan.csv.code": ("Code", "Código", "Código"),
    "plan.csv.volume": ("Volume (m³)", "Volume (m³)", "Volumen (m³)"),
    "plan.usage": ("Budget and space", "Orzamento e espazo", "Presupuesto y espacio"),
    "plan.usage.alt": (
        "Budget and space used by each policy against the limits; the plan spends {spend}",
        "Orzamento e espazo que usa cada política fronte aos límites; o plan gasta {spend}",
        "Presupuesto y espacio que usa cada política frente a los límites; el plan gasta {spend}",
    ),
    "plan.chart.budget": ("Budget", "Orzamento", "Presupuesto"),
    "plan.chart.space": ("Warehouse space", "Espazo no almacén", "Espacio en el almacén"),
    "plan.chart.stored": (
        "In stock and in transit",
        "En stock e en camiño",
        "En stock y en camino",
    ),
    "plan.chart.order": ("New orders", "Pedidos novos", "Pedidos nuevos"),
    "plan.chart.over": ("Exceeds the limit", "Supera o límite", "Supera el límite"),
    "plan.chart.limit": ("Limit", "Límite", "Límite"),
    "plan.compare": (
        "Comparison with other policies",
        "Comparación con outras políticas",
        "Comparación con otras políticas",
    ),
    "plan.compare.caption": (
        "All policies face the same simulated demand. Losses before today’s orders can arrive "
        "are the same for all and are left out of the margin.",
        "Todas as políticas afrontan a mesma demanda simulada. As perdas anteriores á chegada "
        "dos pedidos de hoxe son iguais para todas e non entran na marxe.",
        "Todas las políticas afrontan la misma demanda simulada. Las pérdidas anteriores a la "
        "llegada de los pedidos de hoy son iguales para todas y no entran en el margen.",
    ),
    "plan.policy.nothing": ("Order nothing", "Non pedir nada", "No pedir nada"),
    "plan.policy.independent": (
        "Each product separately",
        "Cada produto por separado",
        "Cada producto por separado",
    ),
    "plan.policy.trimmed": (
        "Same, cut evenly to fit",
        "Igual, recortado a partes iguais",
        "Igual, recortado a partes iguales",
    ),
    "plan.policy.optimized": ("Optimized plan", "Plan optimizado", "Plan optimizado"),
    "plan.col.policy": ("Policy", "Política", "Política"),
    "plan.col.fits": ("Within limits", "Dentro dos límites", "Dentro de los límites"),
    "plan.yes": ("Yes", "Si", "Sí"),
    "plan.no": ("No", "Non", "No"),
    "plan.col.fill": (
        "Weighted fill rate",
        "Demanda servida ponderada",
        "Demanda servida ponderada",
    ),
    "plan.col.fill.help": (
        "Share of demand served until the next order arrives, weighted by sales value. Includes "
        "days before today’s order can arrive.",
        "Parte da demanda servida ata que chegue o seguinte pedido, ponderada polo valor das "
        "vendas. Inclúe os días anteriores á chegada do pedido de hoxe.",
        "Parte de la demanda servida hasta que llegue el siguiente pedido, ponderada por el "
        "valor de las ventas. Incluye los días anteriores a la llegada del pedido de hoy.",
    ),
    "plan.col.saved": (
        "Margin loss avoided",
        "Perda de marxe evitada",
        "Pérdida de margen evitada",
    ),
    "plan.col.below": (
        "Products below target",
        "Produtos baixo o obxectivo",
        "Productos bajo el objetivo",
    ),
    "plan.excess": ("Idle capital", "Capital morto", "Capital muerto"),
    "plan.excess.none": (
        "No product has excess stock above {days} days of demand.",
        "Ningún produto ten exceso de stock por riba de {days} días de demanda.",
        "Ningún producto tiene exceso de stock por encima de {days} días de demanda.",
    ),
    "plan.excess.total": (
        "Up to {amount} could be released from stock above {days} days of demand, saving "
        "{saving} a year in holding costs.",
        "Poderíanse liberar ata {amount} do stock que supera os {days} días de demanda, e "
        "aforrar {saving} ao ano en almacenamento.",
        "Se podrían liberar hasta {amount} del stock que supera los {days} días de demanda, y "
        "ahorrar {saving} al año en almacenamiento.",
    ),
    "plan.col.cover": ("Days of cover", "Días de cobertura", "Días de cobertura"),
    "plan.col.cover.help": (
        "Empty if the product has no demand.",
        "Baleiro se o produto non ten demanda.",
        "Vacío si el producto no tiene demanda.",
    ),
    "plan.col.excess": ("Excess units", "Unidades de máis", "Unidades de más"),
    "plan.col.release": ("Capital to release", "Capital liberable", "Capital liberable"),
    "plan.hidden": (
        "Demand hidden by stockouts",
        "Demanda oculta polas roturas",
        "Demanda oculta por las roturas",
    ),
    "plan.hidden.caption": (
        "Sales on days that ended without stock are only a minimum. The plan uses the corrected "
        "demand.",
        "As vendas dos días que remataron sen stock son só un mínimo. O plan usa a demanda "
        "corrixida.",
        "Las ventas de los días que terminaron sin stock son solo un mínimo. El plan usa la "
        "demanda corregida.",
    ),
    "plan.col.days": ("Censored days", "Días censurados", "Días censurados"),
    "plan.col.observed": (
        "Units sold per day",
        "Unidades vendidas ao día",
        "Unidades vendidas al día",
    ),
    "plan.col.corrected": (
        "Estimated demand per day",
        "Demanda estimada ao día",
        "Demanda estimada al día",
    ),
    "plan.col.change": ("Correction", "Corrección", "Corrección"),
}


@dataclass(frozen=True)
class Translator:
    """``t(key, **params)`` plus number, percentage, money and date formatting."""

    lang: str = "en"

    def __post_init__(self):
        if self.lang not in LANGUAGES:
            raise ValueError(f"unknown language: {self.lang!r}")

    def __call__(self, key: str, **params) -> str:
        template = TEXTS[key][LANGUAGES.index(self.lang)]
        return template.format(**{name: self._show(value) for name, value in params.items()})

    def _show(self, value) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, tuple):  # column names
            return ", ".join(self(f"column.{name}") for name in value)
        return self.num(value, 0 if float(value).is_integer() else 2)

    def notice(self, text: str) -> str:
        """Translate a ``Notice``; any other string is returned unchanged."""
        return self(text.key, **text.params) if isinstance(text, Notice) else text

    def num(self, value: float, decimals: int = 0) -> str:
        """Number in the language of the translator."""
        return num(value, decimals, lang=self.lang)

    def pct(self, value: float, decimals: int = 1) -> str:
        """Percentage from a fraction."""
        return pct(value, decimals, lang=self.lang)

    def money(self, value: float, decimals: int = 0) -> str:
        """Amount in euros."""
        return money(value, decimals, lang=self.lang)

    def date(self, value: pd.Timestamp) -> str:
        """Date in the usual order of the language."""
        return f"{value:%d %b %Y}" if self.lang == "en" else f"{value:%d/%m/%Y}"


class Notice(str):
    """English message that can be translated later."""

    key: str
    params: dict

    def __new__(cls, key: str, **params):
        self = super().__new__(cls, Translator("en")(key, **params))
        self.key, self.params = key, params
        return self

    def __getnewargs_ex__(self):  # keeps key and params when pickled or copied
        return (self.key,), self.params
