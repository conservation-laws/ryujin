//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2020 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/base/patterns_conversion.h>
#include <ryujin/geometries/geometry.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/point.h>
#include <deal.II/base/types.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/shared_tria.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping_q_cache.h>
#include <deal.II/grid/tria.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ryujin
{
  /**
   * An enum of type dealii::types::boundary_id that provides an mnemonic
   * for prescribing different boundary conditions on faces.
   *
   * @note In deal.II boundary ids are prescribed on faces. However, in our
   * stencil-based method we need such an information for individual
   * boundary degrees of freedom. Thus, the face boundary indicator has to
   * be translated to individual degrees of freedom which happens in
   * OfflineData::prepare() when constructing the
   * OfflineData::boundary_map_ object.
   *
   * @note OfflineData::boundary_map_ is a std::vector that stores all
   * encountered boundary conditions for an individual degree of freedom.
   * The individual algebraic constraints are applied in descending order
   * of the boundary id, i.e., slip and no slip conditions last.
   * Nevertheless, it is important to ensure that neighboring boundary
   * conditions are compatible. For example, inflow conditions prescribed
   * via a Boundary::dirichlet face neighboring a Boundary::no_slip face have to
   * ensure that they prescribe a state compatible with the no slip
   * condition, etc.
   *
   * @note Data structures in OfflineData are initialized with the ensemble
   * subrange communicator stored in MPIEnsemble.
   *
   * @ingroup MeshAndOfflineData
   */
  enum Boundary : dealii::types::boundary_id {
    /**
     * The "do nothing" outflow boundary condition: no special treatment of
     * the boundary degree of freedom. For stability reasons it is
     * important to ensure that this boundary id is only prescribed on
     * degrees of freedom with a velocity vector pointing outward of the
     * computational domain <b>and</b> coming from the interior of the
     * domain.
     */
    do_nothing = 0,

    /**
     * Prescribe periodic boundary conditions by identifying opposing
     * degrees of freedom. This currently requires a mesh with "standard
     * orientation".
     */
    periodic = 1,

    /**
     * On (free) slip boundary degrees of freedom we enforce a vanishing
     * normal component of the momentum in the Euler module. This is done
     * by explicitly removing the normal component of the momentum for the
     * degree of freedom at the end of TimeStep::euler_step(). In the
     * dissipation module \f$v\cdot n\f$ is enforced strongly which leads
     * to a natural boundary condition on the symmetric stress tensor:
     * \f$\tau\cdot\mathbb{S}(v)\cdot\vec n\f$.
     */
    slip = 2,

    /**
     * On no-slip boundary degrees of freedom we enforce a vanishing normal
     * component of the momentum in the Euler module. This is done by
     * explicitly removing the normal component of the momentum for the
     * degree of freedom at the end of TimeStep::euler_step(). In the
     * dissipation module a vanishing velocity \f$v=0\f$ is enforced
     * strongly.
     */
    no_slip = 3,

    /**
     * On degrees of freedom marked as Dirichlet boundary we reset the
     * state of the degree of freedom to the value of
     * InitialData::initial_state(). Such Dirichlet conditions can only be
     * meaningfully enforced as inflow conditions, i.e., the velocity
     * vector associated with a Dirichlet boundary degree of freedom has to
     * point into the computational domain, and no "backward traveling"
     * shock front or other flow feature must reach a Dirichlet boundary
     * degree of freedom during the computation.
     */
    dirichlet = 4,

    /**
     * On degrees of freedom marked as a "dynamic" boundary we distinguish
     * four cases (for the compressible Euler equations or related PDEs):
     *  - supersonic inflow, where we reset the state of a boundary degree
     *    of freedom to the value returned by InitialData::initial_state().
     *    This is equivalent to "dirichlet" boundary conditions.
     *  - supersonic outflow, where we do nothing, similarly to the "do
     *    nothing" boundary conditions.
     *  - in case of subsonic in-, or outflow the state of a boundary
     *    degree of freedom is translated into "Riemann characteristics"
     *    and the values of all incoming characteristics are replaced by
     *    the corresponding value of the state returned by
     *    InitialData::initial_state().
     */
    dynamic = 5,

    /**
     * For the Euler and shallow Water equations: On degrees of freedom
     * marked as "dirichlet momentum" boundary, we reset only the momentum
     * of the degree of freedom to the value of
     * InitialData::initial_state(). Where appropriate, we keep water
     * height h, density rho, and internal energy e of the boundary state.
     * Such conditions are used, for example, in many steady state problems
     * for the shallow water equations with inflow conditions.
     */
    dirichlet_momentum = 6,

    /**
     * For the Euler and shallow Water equations: On degrees of freedom
     * marked as "dirichlet velocity" boundary, we reset only the velocity
     * of the degree of freedom to the value of
     * InitialData::initial_state(). Where appropriate, we keep water
     * height h, density rho, and internal energy e of the boundary state.
     */
    dirichlet_velocity = 7
  };


  /**
   * An enum class for setting the finite element ansatz.
   *
   * @ingroup MeshAndOfflineData
   */
  enum class Ansatz {
    /** cG Q1: continuous bi- (tri-) linear Lagrange elements */
    cg_q1,

    /** cG Q2: continuous bi- (tri-) quadratic Lagrange elements */
    cg_q2,

    /** cG Q3: continuous bi- (tri-) cubic Lagrange elements */
    cg_q3,

    /** dG Q1: discontinuous bi- (tri-) linear Lagrange elements */
    dg_q1,

    /** dG Q2: discontinuous bi- (tri-) quadratic Lagrange elements */
    dg_q2,

    /** dG Q3: discontinuous bi- (tri-) cubic Lagrange elements */
    dg_q3,

    /**
     * broken Q1: discontinuous bi- (tri-) linear Lagrange elements
     * without face coupling. The degrees of freedom of neighboring cells
     * do not couple: the stencil and all matrices are cell local.
     */
    broken_q1,

    /**
     * broken Q2: discontinuous bi- (tri-) quadratic Lagrange elements
     * without face coupling
     */
    broken_q2,

    /**
     * broken Q3: discontinuous bi- (tri-) cubic Lagrange elements without
     * face coupling
     */
    broken_q3
  };
} // namespace ryujin

#ifndef DOXYGEN
DECLARE_ENUM(ryujin::Boundary,
             LIST({ryujin::Boundary::do_nothing, "do nothing"},
                  {ryujin::Boundary::periodic, "periodic"},
                  {ryujin::Boundary::slip, "slip"},
                  {ryujin::Boundary::no_slip, "no slip"},
                  {ryujin::Boundary::dirichlet, "dirichlet"},
                  {ryujin::Boundary::dynamic, "dynamic"},
                  {ryujin::Boundary::dirichlet_momentum, "dirichlet momentum"},
                  {ryujin::Boundary::dirichlet_velocity,
                   "dirichlet velocity"}));

DECLARE_ENUM(ryujin::Ansatz,
             LIST({ryujin::Ansatz::cg_q1, "cG Q1"},
                  {ryujin::Ansatz::cg_q2, "cG Q2"},
                  {ryujin::Ansatz::cg_q3, "cG Q3"},
                  {ryujin::Ansatz::dg_q1, "dG Q1"},
                  {ryujin::Ansatz::dg_q2, "dG Q2"},
                  {ryujin::Ansatz::dg_q3, "dG Q3"},
                  {ryujin::Ansatz::broken_q1, "broken Q1"},
                  {ryujin::Ansatz::broken_q2, "broken Q2"},
                  {ryujin::Ansatz::broken_q3, "broken Q3"}));
#endif

namespace ryujin
{
  /**
   * An enum class for setting the type of Triangulation that should be
   * constructed.
   *
   * @ingroup MeshAndOfflineData
   */
  enum class MeshType {
    /** Use serial dealii::Triangulation<structdim, dim> */
    serial,
    /** Use parallel dealii::parallel::shared::Triangulation<structdim, dim> */
    parallel_shared,
    /** Use parallel dealii::parallel::distributed::Triangulation<structdim,
       dim> */
    parallel_distributed,
    /** Use parallel
       dealii::parallel::fullydistributed::Triangulation<structdim, dim> */
    parallel_fullydistributed
  };
} // namespace ryujin

#ifndef DOXYGEN
DECLARE_ENUM(ryujin::MeshType,
             LIST({ryujin::MeshType::serial, "serial"},
                  {ryujin::MeshType::parallel_shared, "parallel shared"},
                  {ryujin::MeshType::parallel_distributed,
                   "parallel distributed"},
                  {ryujin::MeshType::parallel_fullydistributed,
                   "parallel fullydistributed"}));
#endif

namespace ryujin
{
  /**
   * This class is as a container for data related to the discretization,
   * this includes the triangulation, finite element, mapping, and
   * quadrature. After prepare() is called, the getter functions
   * Discretization::triangulation(), Discretization::finite_element(),
   * Discretization::mapping(), and Discretization::quadrature() return
   * valid const references to the mentioned objects.
   *
   * The class uses dealii::ParameterAcceptor to handle a multitude of
   * parameters to control the creation of meshes for a variety of
   * benchmark configurations and to read in meshes in one of the formats
   * supported by the deal.II library.
   *
   * The template parameters follow the deal.II convention for
   * dealii::Triangulation<structdim, dim>: @p structdim is the intrinsic
   * dimension of the mesh and @p dim the dimension of the space it is
   * embedded in. For @p structdim < @p dim the mesh describes a curve or
   * surface (co-dimension one or two).
   *
   * @ingroup MeshAndOfflineData
   */
  template <int structdim, int dim = structdim>
  class Discretization final : public dealii::ParameterAcceptor
  {
  public:
    /**
     * @name Typedefs and constexpr constants
     */
    //@{

    /**
     * A collection of mappings, finite elements, and quadratures that are
     * set up by the Discretization class. We create a dedicated struct
     * with all unique_ptr to keep the interface to
     * Geometry::populate_hp_collections() sane.
     */
    struct Collection {
      std::unique_ptr<const dealii::hp::MappingCollection<structdim, dim>>
          mapping;
      std::unique_ptr<const dealii::hp::FECollection<structdim, dim>>
          finite_element_cg;
      std::unique_ptr<const dealii::hp::FECollection<structdim, dim>>
          finite_element_dg;
      std::unique_ptr<const dealii::hp::QCollection<structdim>> quadrature;
      std::unique_ptr<const dealii::hp::QCollection<structdim>>
          quadrature_high_order;
      std::unique_ptr<const dealii::hp::QCollection<structdim>>
          nodal_quadrature;
      std::unique_ptr<const dealii::hp::QCollection<1>> quadrature_1d;
      std::unique_ptr<const dealii::hp::QCollection<1>> nodal_quadrature_1d;
      std::unique_ptr<const std::vector<dealii::hp::QCollection<structdim - 1>>>
          face_quadrature;
      std::unique_ptr<const std::vector<dealii::hp::QCollection<structdim - 1>>>
          face_nodal_quadrature;
    };

    /**
     * A forward transformation that maps points of the triangulation to
     * the actual geometry, see Geometry::transformation().
     */
    using Transformation = std::function<dealii::Point<dim>(
        const typename dealii::Triangulation<structdim, dim>::cell_iterator &,
        const dealii::Point<dim> &)>;

    //@}
    /**
     * @name Constructor and setup
     */
    //@{

    /**
     * Constructor.
     */
    Discretization(const MPIEnsemble &mpi_ensemble,
                   const std::string &subsection = "/Discretization");

    /**
     * Create the triangulation, set up the finite element, mapping and
     * quadrature objects, distribute degrees of freedom, and update the
     * mapping. After prepare() the object is fully set up.
     */
    void prepare(const std::string &base_name);

    /**
     * Create the DoFHandler objects (if necessary) and distribute degrees
     * of freedom for the continuous ("cG") and discontinuous ("dG")
     * variant of the selected finite element space. This function has to
     * be called again after the topology of the triangulation has changed
     * (after a mesh adaptation, or after loading a checkpoint).
     *
     * @note OfflineData::prepare() subsequently renumbers the degrees of
     * freedom.
     */
    void distribute_dofs();

    /**
     * Recompute the cached mapping after the triangulation, or the
     * transformation(), has changed.
     *
     * The mapping is a MappingQCache for the standard Q_k setup on
     * quadrilateral or hexahedral meshes.
     */
    void update_mapping();

    //@}
    /**
     * @name Information and statistics
     */
    //@{

    /**
     * Return a read-only const reference to the selected geometry.
     */
    ACCESSOR_READ_ONLY(selected_geometry)

    /**
     * Return a read-only const reference to the finite element ansatz.
     */
    ACCESSOR_READ_ONLY(ansatz)

    /**
     * Return a boolean indicating whether the chosen Ansatz space is
     * discontinuous.
     */
    bool have_discontinuous_ansatz() const
    {
      switch (ansatz_) {
      case Ansatz::cg_q1:
        [[fallthrough]];
      case Ansatz::cg_q2:
        [[fallthrough]];
      case Ansatz::cg_q3:
        return false;

      case Ansatz::dg_q1:
        [[fallthrough]];
      case Ansatz::dg_q2:
        [[fallthrough]];
      case Ansatz::dg_q3:
        [[fallthrough]];
      case Ansatz::broken_q1:
        [[fallthrough]];
      case Ansatz::broken_q2:
        [[fallthrough]];
      case Ansatz::broken_q3:
        return true;
      }

      Assert(false, dealii::ExcInternalError());
      __builtin_trap();
    }

    /**
     * Return a boolean indicating whether the degrees of freedom of
     * neighboring cells couple via face integrals, as is the case for a
     * discontinuous Galerkin ("dG") ansatz.
     */
    bool have_face_coupling() const
    {
      switch (ansatz_) {
      case Ansatz::dg_q1:
        [[fallthrough]];
      case Ansatz::dg_q2:
        [[fallthrough]];
      case Ansatz::dg_q3:
        return true;

      case Ansatz::cg_q1:
        [[fallthrough]];
      case Ansatz::cg_q2:
        [[fallthrough]];
      case Ansatz::cg_q3:
        [[fallthrough]];
      case Ansatz::broken_q1:
        [[fallthrough]];
      case Ansatz::broken_q2:
        [[fallthrough]];
      case Ansatz::broken_q3:
        return false;
      }

      Assert(false, dealii::ExcInternalError());
      __builtin_trap();
    }

    /**
     * Return a boolean indicating whether the chosen Ansatz is "broken":
     * a discontinuous ansatz without face coupling.
     */
    bool have_broken_ansatz() const
    {
      return have_discontinuous_ansatz() && !have_face_coupling();
    }

    /**
     * Return the polynomial degree of the chosen finite element ansatz.
     */
    unsigned int polynomial_degree() const
    {
      switch (ansatz_) {
      case Ansatz::cg_q1:
        [[fallthrough]];
      case Ansatz::dg_q1:
        [[fallthrough]];
      case Ansatz::broken_q1:
        return 1;
      case Ansatz::cg_q2:
        [[fallthrough]];
      case Ansatz::dg_q2:
        [[fallthrough]];
      case Ansatz::broken_q2:
        return 2;
      case Ansatz::cg_q3:
        [[fallthrough]];
      case Ansatz::dg_q3:
        [[fallthrough]];
      case Ansatz::broken_q3:
        return 3;
      }

      Assert(false, dealii::ExcInternalError());
      __builtin_trap();
    }

    /**
     * Return a mutable reference to the refinement variable.
     */
    ACCESSOR(refinement)

    /**
     * Return whether prepare() has created the triangulation.
     */
    bool has_triangulation() const
    {
      return triangulation_ != nullptr;
    }

    /**
     * Return a mutable reference to the triangulation.
     */
    ACCESSOR(triangulation)

    /**
     * Return a read-only const reference to the triangulation.
     */
    ACCESSOR_READ_ONLY(triangulation)

    /**
     * Return a mutable reference to the DoFHandler for the continuous
     * ("cG") variant of the selected finite element space.
     */
    ACCESSOR(dof_handler_cg)

    /**
     * Return a read-only const reference to the DoFHandler for the
     * continuous ("cG") variant of the selected finite element space.
     *
     * @note If the selected finite element space is continuous then this
     * method simply returns the same object as dof_handler().
     */
    ACCESSOR_READ_ONLY(dof_handler_cg)

    /**
     * Return a mutable reference to the DoFHandler for the discontinuous
     * ("dG") variant of the selected finite element space.
     */
    ACCESSOR(dof_handler_dg)

    /**
     * Return a read-only const reference to the DoFHandler for the
     * discontinuous ("dG") variant of the selected finite element space.
     *
     * @note If the selected finite element space is discontinuous then
     * this method simply returns the same object as dof_handler().
     */
    ACCESSOR_READ_ONLY(dof_handler_dg)

    /**
     * Return a mutable reference to the DoFHandler of the selected finite
     * element space.
     */
    dealii::DoFHandler<structdim, dim> &dof_handler()
    {
      return have_discontinuous_ansatz() ? dof_handler_dg() : dof_handler_cg();
    }

    /**
     * Return a read-only const reference to the DoFHandler of the selected
     * finite element space.
     */
    const dealii::DoFHandler<structdim, dim> &dof_handler() const
    {
      return have_discontinuous_ansatz() ? dof_handler_dg() : dof_handler_cg();
    }

    /**
     * Return a mutable reference to the transformation used for the
     * MappingQCache object.
     *
     * @note The transformation will be set initially during the
     * prepare() call provided the selected geometry sets
     * Geometry::transformation(). An empty transformation is treated as
     * the identity.
     *
     * @note After updating the transformation a call to update_mapping()
     * is required to reinitialize the underlying MappingQCache.
     */
    ACCESSOR(transformation)

    /**
     * Return a read-only const reference to the transformation.
     */
    ACCESSOR_READ_ONLY(transformation)

    /**
     * Return a read-only const reference to the mapping.
     *
     * @note The accessor returns an MappingCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, mapping)

    /**
     * Return a read-only const reference to a continuous ("cG") variant
     * of the selected finite element space.
     *
     * @note If the selected finite element space is continuous then this
     * method simply returns the same object as finite_element().
     *
     * @note The accessor returns an FECollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, finite_element_cg)

    /**
     * Return a read-only const reference to a discontinuous ("dG")
     * variant of the selected finite element space.
     *
     * @note If the selected finite element space is discontinuous then
     * this method simply returns the same object as finite_element().
     *
     * @note The accessor returns an FECollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, finite_element_dg)

    /**
     * Return a read-only const reference to the selected finite element.
     *
     * @note The accessor returns an FECollection object.
     */
    const dealii::hp::FECollection<structdim, dim> &finite_element() const
    {
      if (have_discontinuous_ansatz())
        return *collection_.finite_element_dg;
      else
        return *collection_.finite_element_cg;
    }

    /**
     * Return a read-only const reference to the quadrature rule.
     *
     * @note The accessor returns an QCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, quadrature)

    /**
     * Return a read-only const reference to a higher order quadrature
     * rule used for computing errors.
     *
     * @note The accessor returns an QCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, quadrature_high_order)

    /**
     * Return a read-only const reference to the nodal quadrature rule
     * (Gauß Lobatto).
     *
     * @note The accessor returns an QCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, nodal_quadrature)

    /**
     * Return a read-only const reference to the 1D quadrature rule.
     *
     * @note The accessor returns an QCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, quadrature_1d)

    /**
     * Return a read-only const reference to the 1D nodal quadrature rule
     * (Gauß Lobatto).
     *
     * @note The accessor returns an QCollection object.
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, nodal_quadrature_1d)

    /**
     * Return a read-only const reference to the face quadrature rules.
     *
     * @note The accessor returns a vector of QCollection objects, one
     * per finite element of the collection, that holds one quadrature per
     * face of the reference cell (or a single quadrature used on all
     * faces).
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, face_quadrature)

    /**
     * Return a read-only const reference to the nodal face quadrature
     * rules (Gauß Lobatto).
     *
     * @note The accessor returns a vector of QCollection objects, see
     * face_quadrature().
     */
    ACCESSOR_CONTAINER_READ_ONLY(collection_, face_nodal_quadrature)

    //@}

  private:
    /**
     * @name Run time options
     */
    //@{

    Ansatz ansatz_;
    MeshType mesh_type_;

    std::string geometry_;

    unsigned int refinement_;

    unsigned int local_refinement_;

    std::string local_refinement_region_;

    bool mesh_writeout_;
    double mesh_distortion_;

    //@}
    /**
     * @name Internal data
     */
    //@{

    const MPIEnsemble &mpi_ensemble_;

    std::vector<std::unique_ptr<Geometry<structdim, dim>>> geometry_list_;
    Geometry<structdim, dim> *selected_geometry_ = nullptr;

    std::unique_ptr<dealii::Triangulation<structdim, dim>> triangulation_;

    std::unique_ptr<dealii::DoFHandler<structdim, dim>> dof_handler_cg_;
    std::unique_ptr<dealii::DoFHandler<structdim, dim>> dof_handler_dg_;

    Collection collection_;
    typename Geometry<structdim, dim>::HP_Collection collection_type_ =
        Geometry<structdim, dim>::HP_Collection::standard_quadrilaterals;

    std::shared_ptr<dealii::MappingQCache<structdim, dim>> mapping_cache_;
    Transformation transformation_;

    //@}

    /**
     * Create a MappingQCache and set it as the mapping of the collection.
     */
    void create_mapping_cache();
  };
} // namespace ryujin
