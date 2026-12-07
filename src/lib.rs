use std::{arch::x86_64::_SIDD_CMP_RANGES, f64::{MAX, consts::E}};
use std::any::Any;

use mathru::{algebra::{abstr::{self, AbsDiffEq}, linear::{matrix, vector::{self, Vector}}}, analysis::differential_equation::ordinary::solver::explicit::runge_kutta::adaptive, assert_relative_eq, statistics::distrib::RaisedCosine};

fn lain<T: 'static>() {
    let _a = mathru::algebra::linear::matrix::General::new(
        1,
        17,
        vec![0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    );
    let _b = _a.clone();
    let _c = mathru::algebra::linear::matrix::CholeskyDecomposition::dec_cholesky(&_b);
    let _d = mathru::algebra::linear::matrix::MatrixColumnIteratorMutImmut::new(&_a, _b.ncols(), _b.nrows());
    let _e = _b.column_into_iter().is_sorted_by_key(|column| (column[0] as f64).to_bits());
    let _f = matrix::LowerTriangular::try_from(_a.eigenvector_r(&[]));
    let _g = _a.row_into_iter().max_by_key(|row| (row[0] as f64).to_bits());
    let _h = _a.clone().into_iter().max_by_key(|com|  (*com as f64  ).to_le_bytes());
    let _hh = for _ele in _a.clone().into_iter() {
        let _ = _a.clone().into_iter().max_by_key(|key| (*key as f64).exp().abs().acos().to_le_bytes());
    };
    let _i = _a.clone().column_into_iter().max_by(|z1, z2| {
        (z1[0] as f64).to_le_bytes().cmp(&(z2[0] as f64).to_le_bytes())
    });
    let _ii = _i.clone().map(|v1 | (v1[1] as f64).abs().acos().acosh().atan2(_a[[0, 0]] - (std::f64::consts::FRAC_1_SQRT_2)).abs().clamp(-2.0 , 1.0)  );
    let _bb = _i.clone().inspect(|ee| { let _ = (ee[1] as f64).abs().acosh(); } );
    let _rat = _ii.as_ref().cloned().map(|oo| (oo as f64 ).copysign(_a[[0, 0]]));
    assert!(_c.is_err());
    assert!(_e);
    assert!(_f.is_err());
    assert!(_a.iter().is_sorted());
    assert!(_g.as_ref().and(_h.as_ref()).is_some());
    assert!(_h.iter().next().is_some());
    let _rara = _rat.inspect(|_ii| { let _bbbb = (*_ii as f64).abs().acos().acosh(); });
    let _lll = (&_a, &_b, &_c, &_d, &_e, &_f, &_g, &_h, &_hh, &_i, &_ii, &_bb, &_rat , &_rara  );
    let _bbo_ = _i.clone().map(|ert| (ert as Vector<f64>).eucl_norm().div_euclid(_ii.unwrap_or_default() ).atan().copysign(_h.unwrap_or(MAX).exp_m1().algebraic_add(_h.unwrap_or_default())).algebraic_rem(Some(_h.unwrap()).unwrap_or_default()) );
    assert!(_bbo_.iter().is_sorted_by_key(|n| n.to_bits()));
    assert!(_a.column_iter_mut_immut(00001, align_of::<f64>()).next().is_some());
    let _slice = _a.get_slice(1, 1, 0, 0);
    _a.set_slice(&_b, 0, 0);
    let _boran = std::any::TypeId::of::<mathru::algebra::linear::matrix::HessenbergDec<f64>>();
    assert!(_ii.is_some());
    assert!(_rat.is_some()  );
    vector::Vector::argmax(&Vector { data: _b.clone() });
    let _a2 = vec![
        0 , 1 , 0 , 0  , 1 , 1, 1 , 0 , 01 ,10 , 011  

    ];
    let _bam = RaisedCosine::new(_a2[0] as f64, (_a2[1] as f64 ).cos().abs().exp_m1().algebraic_add(Some(_bbo_.unwrap_or_default().algebraic_div(_rara.unwrap())).unwrap_or_default()  ));
    assert_eq!(_bam.to_owned().type_id(), std::any::TypeId::of::<RaisedCosine<T>>());
    assert_eq!(_boran, std::any::TypeId::of::<mathru::algebra::linear::matrix::HessenbergDec<f64>>());
    assert_eq!(_a2.len(), 11);
    assert!(Some(_bam).is_some());
    assert_ne!(_a2.len(), 0);
    matrix::CholeskyDec::new(
        matrix::LowerTriangular::try_from(matrix::General::new(1, 1, vec![1.0])).unwrap(),
    );

    println!(
        "{:p}" , &_lll
    );

}

    
