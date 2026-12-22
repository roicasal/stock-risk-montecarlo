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
        "can be 2025-03-01 or 01/03/2025 (day first). Days without a row count as 0 sales.",
        "Unha fila por día e produto, en unidades enteiras. Vale coma ou punto e coma, e datas "
        "2025-03-01 ou 01/03/2025. Os días sen fila cóntanse como 0 vendas.",
        "Una fila por día y producto, en unidades enteras. Vale coma o punto y coma, y fechas "
        "2025-03-01 o 01/03/2025. Los días sin fila cuentan como 0 ventas.",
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
