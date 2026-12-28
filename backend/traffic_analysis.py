from decimal import Decimal
from math import asin, cos, isfinite, radians, sin, sqrt
from typing import ClassVar, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


DJ_LIMIT = Decimal('0.85')
CLASS_NAMES = ('Sepeda Motor', 'Mobil', 'Kendaraan Berat')
LEGACY_CLASSES = {'Bus', 'Mobil Penumpang', 'Sepeda Motor', 'Truck'}
DIRECTIONS = ('kiri_ke_kanan', 'atas_ke_bawah', 'kanan_ke_kiri', 'bawah_ke_atas')
Direction = Literal['kiri_ke_kanan', 'atas_ke_bawah', 'kanan_ke_kiri', 'bawah_ke_atas']
LegacyDiagonal = Literal['ke_kanan_bawah', 'ke_kiri_bawah', 'ke_kiri_atas', 'ke_kanan_atas']


class Point(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Calibration(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    factor_sets: ClassVar = (set(CLASS_NAMES),)

    source: Literal['jogjakota', 'jogjaprov']
    origin: Optional[str] = Field(default=None, min_length=1, max_length=120)
    destination: Optional[str] = Field(default=None, min_length=1, max_length=120)
    direction: Direction
    capacity_smp_hour: Optional[Decimal] = Field(default=None, gt=0, max_digits=12, decimal_places=6)
    factors: Optional[dict[str, Decimal]] = None
    reference: Optional[str] = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode='after')
    def validate_calibration(self):
        fields = (self.capacity_smp_hour, self.factors, self.reference)
        if all(value is None for value in fields):
            return self
        if any(value is None for value in fields):
            raise ValueError('Lengkapi semua parameter DJ atau kosongkan semuanya untuk hitung kendaraan saja')
        if set(self.factors) not in self.factor_sets or any(
            not factor.is_finite() or not Decimal(0) < factor <= 100 for factor in self.factors.values()
        ):
            raise ValueError('Isi faktor SMP positif untuk motor, mobil, dan bus/truk')
        return self


class Road(Calibration):
    factor_sets: ClassVar = (*Calibration.factor_sets, LEGACY_CLASSES)
    direction: Direction | LegacyDiagonal
    roi: Optional[list[Point]] = Field(default=None, min_length=3, max_length=64)
    roi_needs_confirmation: bool = False

    def current_factors(self):
        if not self.factors or 'Bus' not in self.factors:
            return self.factors
        factors = {'Sepeda Motor': self.factors['Sepeda Motor'], 'Mobil': self.factors['Mobil Penumpang']}
        if self.factors['Bus'] == self.factors['Truck']:
            factors['Kendaraan Berat'] = self.factors['Bus']
        return factors


class TrafficConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    minimum_active_seconds: int = Field(default=900, ge=1)
    roads: dict[str, Road] = Field(default_factory=dict)

    def session_snapshot(self) -> str:
        # Only convert new sessions: historical DJ depends on the original, separate bus and truck factors.
        snapshot = self.model_copy(deep=True)
        for road in snapshot.roads.values():
            road.factors = road.current_factors()
            if road.factors and 'Kendaraan Berat' not in road.factors:
                road.capacity_smp_hour = road.factors = road.reference = None
        return snapshot.model_dump_json()


def vehicle_counts(counts: dict) -> dict:
    return {
        'Sepeda Motor': counts.get('Sepeda Motor', 0),
        'Mobil': counts.get('Mobil', 0) + counts.get('Mobil Penumpang', 0),
        'Kendaraan Berat': counts.get('Kendaraan Berat', 0) + counts.get('Bus', 0) + counts.get('Truck', 0),
    }


def road_metrics(road: Road, counts: dict, active_seconds: int) -> dict:
    smp = sum((factor * counts.get(name, 0) for name, factor in road.factors.items()), Decimal(0))
    hourly = smp * 3600 / active_seconds
    dj = hourly / road.capacity_smp_hour
    return {'smp_hour': hourly, 'dj': dj, 'potential_congestion': dj > DJ_LIMIT}


def camera_coordinates(lat, lng) -> Optional[tuple[float, float]]:
    if (isinstance(lat, (int, float)) and isinstance(lng, (int, float))
            and isfinite(lat) and isfinite(lng) and abs(lat) <= 90 and abs(lng) <= 180):
        return lat, lng
    return None


def nearby_alternative(locations: dict, weights: dict[str, Decimal], blocked: str, approaches: dict[str, str]) -> Optional[dict]:
    approach = approaches.get(blocked)
    if blocked not in locations or not approach:
        return None
    lat, lng = map(radians, locations[blocked])
    candidates = []
    for slug, dj in weights.items():
        if slug == blocked or dj > DJ_LIMIT or slug not in locations or approaches.get(slug) != approach:
            continue
        other_lat, other_lng = map(radians, locations[slug])
        a = sin((other_lat - lat) / 2) ** 2 + cos(lat) * cos(other_lat) * sin((other_lng - lng) / 2) ** 2
        distance = 12_742_000 * asin(sqrt(min(1, a)))
        candidates.append((distance, dj, slug))
    if not candidates:
        return None
    distance, dj, slug = min(candidates)
    return {'road_slug': slug, 'dj': dj, 'distance_m': round(distance)}
